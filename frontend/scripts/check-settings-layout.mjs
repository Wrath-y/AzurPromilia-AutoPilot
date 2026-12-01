import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import vm from 'node:vm'
import ts from 'typescript'

// 只装载实际展示投影与 SettingsPage；用合成 schema 替换查询和渲染边界，不启动浏览器或引擎。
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
  })
  return exports
}

const visibility = await load('../src/lib/config-visibility.ts')
const patrol = await load('../src/lib/patrol-state.ts')
const scaleRetryKey = 'AA尺度定位备用'
const expectedGroups = {
  flight: ['起飞方式', '飞行速度(单位)', '地面速度(单位)', '停键点按S刹车', '刹车点按时长(秒)'],
  camera: ['镜头转向灵敏度(像素/度)', '镜头转向反向', '镜头灵敏度在线标定', '镜头转向死区(度)', '镜头单次转向上限(像素)', '终点允许小地图确认', '镜头弧线过点', 'B实测航迹镜头纠正'],
  localization: [patrol.MINIMAP_MASK_KEY, '大地图校准间隔(秒)', '_特殊巡航校准间隔秒'],
  calibration: ['米↔单位换算', '_速度增益(实测)', '速度采样间隔(秒)', '饱食度采样间隔(秒)', 'TP落地朝向覆盖', '固定镜头标识', '巡航测试按键时长(秒)'],
  safety: ['截图后端', '游戏内巡航HUD', '急停热键', '_全图巡航时长上限(秒)', patrol.PATROL_FAILURE_POLICY_KEY, '失败截图调试'],
  experimental: ['发现识别模型', '后台运行（实验）', '小地图可信分数', '小地图警戒分数', '小地图watch融合权重', '小地图低分连击上限', '盲推额度倍率', '小地图朝向算法', scaleRetryKey],
}
const expectedTitles = ['飞行与动作', '转向与过点', '定位与恢复', '速度与校准', '安全与诊断', '实验性选项']
const hiddenKeys = [
  '冲刺加速', '冲刺时长(秒)', '冲刺冷却(秒)',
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
  '启用旧版方案C', 'A大角快速转向', 'A跟随宽容恢复', 'B大角两阶段转向', 'B预测偏航恢复',
  'AA报告发布', 'AA持键续期', 'AA转身控制', 'AA发现领取',
  'AA定位影子', 'AA图标掩膜影子', 'AA跳变隔离影子', 'AA蛋壳复核影子',
  'AA图标时序识别', 'AA固定站点绑定',
  '_起飞方式已确认',
]
const expectedAdvanced = [
  '冲刺时长(秒)',
  '冲刺冷却(秒)',
  '刹车点按时长(秒)',
  '镜头灵敏度在线标定',
  '镜头转向死区(度)',
  '镜头单次转向上限(像素)',
  'A大角快速转向',
  'A跟随宽容恢复',
  'B大角两阶段转向',
  'B预测偏航恢复',
  'B实测航迹镜头纠正',
  'B转身点按时长倍率',
  '小地图可信分数',
  '小地图警戒分数',
  '小地图watch融合权重',
  '小地图低分连击上限',
  '大地图校准间隔(秒)',
  '_特殊巡航校准间隔秒',
  '小地图朝向算法',
  '米↔单位换算',
  '_速度增益(实测)',
  'TP落地朝向覆盖',
  '固定镜头标识',
  '巡航测试按键时长(秒)',
]
const knownKeys = Object.values(expectedGroups).flat()
const futureKeys = ['_未来新增阈值', '地图预览倍率', '_检测间隔(秒)的新项', '前缀运行模式', '检测间隔(秒)']
const freeze = (value) => {
  if (value && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child)
    Object.freeze(value)
  }
  return value
}
const values = {
  地图: 'synthetic-map',
  运行模式: '录制模式',
  扫描方式: '奇波点位巡航',
  校准策略: '仅小地图',
  巡航航线: ['201', '202'],
  巡航控制方式: patrol.PATROL_WASD,
  镜头导航方案: patrol.PATROL_SCHEME_DEFAULT,
  [patrol.PERCEPTION_MODE_KEY]: patrol.PERCEPTION_EXISTING,
  固定镜头标识: 'synthetic-camera-cache',
  TP落地朝向覆盖: { 'synthetic-map': { '100,200': 45 } },
}
const makeItem = (key) => ({
  key,
  label: key,
  desc: `${key}的原始说明`,
  type: key === patrol.MINIMAP_MASK_KEY ? 'bool' : (key === scaleRetryKey) ? 'drop_down' : key === 'TP落地朝向覆盖' ? 'json' : 'str',
  value: key === patrol.MINIMAP_MASK_KEY ? false : (key === scaleRetryKey) ? 'off' : values[key] ?? `${key}的原值`,
  default: key === patrol.MINIMAP_MASK_KEY ? false : (key === scaleRetryKey) ? 'off' : `${key}的默认值`,
  options: (key === scaleRetryKey) ? ['off', 'guarded'] : key === patrol.PERCEPTION_MODE_KEY
    ? [patrol.PERCEPTION_EXISTING, patrol.PERCEPTION_SHADOW, patrol.PERCEPTION_EGG_TRIAL] : [],
  min: null,
  max: null,
  step: 0,
  ...(key === patrol.PATROL_FAILURE_POLICY_KEY ? {
    type: 'drop_down', value: 'teleport', default: 'teleport',
    options: ['rejoin', 'teleport', 'defer'],
    option_labels: { rejoin: '接回策略', teleport: '传送策略', defer: '延后策略' },
  } : {}),
})
const makeSchema = (extraKeys = []) => {
  // 故意打散原分类与参数次序，验证展示顺序不依赖后端旧分类。
  const items = [...knownKeys, ...hiddenKeys, ...extraKeys].reverse().map(makeItem)
  return freeze({
    ready: true,
    readonly: true,
    categories: [
      { key: 'legacy', title: '兼容分类', items: items.filter((_, index) => index % 2 === 0) },
      { key: 'mixed', title: '混合分类', items: items.filter((_, index) => index % 2 === 1) },
      { key: 'empty', title: '空分类', items: [] },
    ],
  })
}
const schema = makeSchema()
const original = structuredClone(schema)
const itemsByKey = new Map(schema.categories.flatMap((category) => category.items).map((item) => [item.key, item]))
const projected = visibility.visibleConfigCategories(schema.categories, undefined, true)
const projectedKeys = projected.flatMap((category) => category.items.map((item) => item.key))
assert.equal(knownKeys.length, 38)
assert.equal(new Set(knownKeys).size, 38)
assert.equal(hiddenKeys.length, 44)
assert.equal(itemsByKey.size, 82)
assert.equal(visibility.isConfigVisible('航线失败时自动跳至下一航线'), false, '旧服务的布尔项仍不提供编辑入口')
assert.deepEqual(structuredClone(projected.map((category) => category.key)), Object.keys(expectedGroups))
assert.deepEqual(structuredClone(projected.map((category) => category.title)), expectedTitles)
assert.deepEqual(structuredClone(projectedKeys), knownKeys)
assert.equal(new Set(projectedKeys).size, 38)
assert.deepEqual(
  Object.fromEntries(visibility.settingsGroups.map((group) => [group.key, structuredClone(group.keys).filter((key) => visibility.isConfigVisible(key) && !visibility.isExperimentalConfig(key))])),
  Object.fromEntries(Object.entries(expectedGroups).filter(([key]) => key !== 'experimental')),
)
for (const category of projected) {
  assert.ok(category.desc.length > 0, `${category.key}应有用途说明`)
  for (const item of category.items) {
    const source = itemsByKey.get(item.key)
    assert.notEqual(item, source)
    assert.deepEqual(structuredClone({ ...item, label: source.label, desc: source.desc }), source)
    assert.doesNotMatch(item.desc, /的原始说明/)
    assert.equal(item.value, source.value)
    assert.equal(item.default, source.default)
  }
}
for (const key of hiddenKeys) {
  assert.equal(visibility.isConfigVisible(key), false, key)
  assert.equal(projectedKeys.includes(key), false, key)
}
for (const key of [...knownKeys, ...futureKeys]) assert.equal(visibility.isConfigVisible(key), true, key)
assert.deepEqual(schema, original)
assert.equal(visibility.visibleConfigCategories(undefined).length, 0)
assert.equal(visibility.visibleConfigCategories([]).length, 0)
assert.equal(visibility.visibleConfigCategories([{ key: 'old', items: hiddenKeys.map(makeItem) }]).length, 0)

const futureSchema = makeSchema(futureKeys)
const futureOriginal = structuredClone(futureSchema)
const futureProjection = visibility.visibleConfigCategories(futureSchema.categories, undefined, true)
assert.equal(futureProjection.length, 6)
const fallback = futureProjection.at(-1)
assert.equal(fallback.key, 'experimental')
assert.equal(fallback.title, '实验性选项')
assert.deepEqual(new Set(fallback.items.map((item) => item.key)), new Set([...expectedGroups.experimental, ...futureKeys]))
assert.ok(fallback.items.filter((item) => futureKeys.includes(item.key)).every((item) => !visibility.isAdvancedConfig(item.key)))
assert.equal(futureProjection.flatMap((category) => category.items).length, 43)
assert.deepEqual(futureSchema, futureOriginal)
const duplicates = visibility.visibleConfigCategories([
  ...schema.categories,
  { key: 'repeat', title: '重复来源', items: knownKeys.map(makeItem) },
], undefined, true)
assert.equal(duplicates.flatMap((category) => category.items).length, 38)
for (const key of [...knownKeys, ...hiddenKeys, ...futureKeys]) {
  assert.equal(visibility.isAdvancedConfig(key), expectedAdvanced.includes(key), key)
  // scale-05 未列入显式实验键：当前作为未知字段回退到实验区。
  assert.equal(visibility.isExperimentalConfig(key), key !== scaleRetryKey && expectedGroups.experimental.includes(key), key)
}
assert.equal(knownKeys.filter(visibility.isAdvancedConfig).length, 17)
assert.equal(knownKeys.filter((key) => !visibility.isAdvancedConfig(key)).length, 21)
console.log('设置映射通过：38项通用设置、44项精确隐藏、完整82项schema冻结不变、未知项可达')

const jsx = (type, props, key) => ({ type, props, key })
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
const rows = (tree) => nodes(tree).filter((node) => node.type === 'row' ||
  (typeof node.type === 'function' && node.props.item?.key === patrol.PERCEPTION_MODEL_KEY))
const button = (tree, label) => find(tree, (node) => node.type === 'button' && text(node) === label)
const snapshot = { enabled: false, running: false, paused: false }
let selected = 'base'
let experimentalUnlocked = true
let query = { data: schema, error: null }
const writes = []
let configBusy = false, recognitionMapBusy = false, mutationBusy = false, healthReadonly = false
let mutateConfig = async (change) => { writes.push(change); return { ok: true } }
let modeHookIndex = 0
const modeHookState = []
let modelQuery = { data: { models: [], selected: { mode: 'existing', model_ref: '', ready: true },
  policy: { backend: 'openvino', device: 'CPU' } }, isPending: false, error: null, refetch: () => {} }
const { SettingsPage } = await load('../src/features/settings/SettingsPage.tsx', {
  react: {
    useRef: (initial) => ({ current: initial }),
    useState: (initial) => {
      const index = modeHookIndex++
      modeHookState[index] ??= initial
      return [modeHookState[index], (value) => { modeHookState[index] = value }]
    },
  },
  'react/jsx-runtime': { jsx, jsxs: jsx },
  'lucide-react': { RotateCcw: 'icon', TriangleAlert: 'icon' },
  '@/components/ui/badge': { Badge: 'badge' },
  '@/components/ui/button': { Button: 'button' },
  '@/components/ui/select': { Select: 'select' },
  '@/components/ui/segmented': { Segmented: 'segmented' },
  '@/features/config/ConfigField': { ConfigRow: 'row' },
  '@/features/setup/ResourceSetupPanel': { ResourceSetupPanel: 'resource-setup' },
  '@/lib/queries': {
    useConfigSchema: () => query,
    useConfigPending: () => configBusy,
    useMapPending: () => recognitionMapBusy,
    useHealth: () => ({ data: { readonly: healthReadonly } }),
    useConfigSet: () => ({ mutateAsync: mutateConfig, isPending: mutationBusy, error: null }),
    usePerceptionModels: (visible) => { assert.equal(visible, true); return modelQuery },
    useConfigReset: () => ({ mutate: (key) => writes.push(key), error: null }),
  },
  '@/lib/utils': { cn: (...classes) => classes.filter(Boolean).join(' ') },
  '@/lib/patrol-state': patrol,
  '@/lib/config-visibility': visibility,
  '@/stores/engine': { useEngine: (selector) => selector({ snapshot }) },
  '@/stores/ui': {
    useUi: () => ({ experimentalUnlocked, settingsSection: selected, setSettingsSection: (key) => (selected = key) }),
  },
  './AboutPage': { AboutPage: 'about' },
  './OptimizationModules': { OptimizationModules: 'optimization-modules' },
})
let tree = SettingsPage()
assert.equal(find(tree, (node) => node.type === 'h2').props.children, '飞行与动作')
assert.equal(selected, 'base', '旧分类回退只影响展示，不补写选择')
assert.ok(button(tree, '关于与诊断'))
assert.equal(button(tree, '兼容分类'), undefined)
const visitedKeys = []
for (const [group, expected] of Object.entries(expectedGroups)) {
  button(tree, expectedTitles[Object.keys(expectedGroups).indexOf(group)]).props.onClick()
  tree = SettingsPage()
  assert.equal(selected, group)
  const activeNav = find(tree, (node) => node.type === 'button' && node.props['aria-current'] === 'page')
  assert.equal(text(activeNav), expectedTitles[Object.keys(expectedGroups).indexOf(group)])
  const allRows = rows(tree)
  const actual = allRows.map((node) => node.props.item.key)
  assert.deepEqual(new Set(actual), new Set(expected), group)
  assert.equal(actual.length, expected.length, group)
  visitedKeys.push(...actual)
  const details = nodes(tree).filter((node) => node.type === 'details')
  const advanced = expected.filter((key) => group !== 'experimental' && expectedAdvanced.includes(key))
  assert.equal(details.length, group === 'experimental' || advanced.length ? 1 : 0, group)
  if (advanced.length) {
    assert.equal(Boolean(details[0].props.open), false, `${group}高级区默认折叠`)
    assert.equal(text(find(details[0], (node) => node.type === 'summary')), '高级参数')
    assert.deepEqual(new Set(rows(details[0]).map((node) => node.props.item.key)), new Set(advanced))
  }
  for (const fieldset of nodes(tree).filter((node) => node.type === 'fieldset')) {
    assert.equal(fieldset.props.disabled, false, 'readonly演示仍保留原会话编辑语义')
    assert.equal(
      find(fieldset, (node) => node.type === 'summary'),
      undefined,
      '折叠开关不进入配置写锁',
    )
  }
  assert.ok(find(tree, (node) => node.type === 'badge' && text(node) === '演示模式 · 修改不写盘'))
  if (group === 'experimental') {
    assert.equal(details.length, 1, '实验页仅新增全部配置的只读适用范围折叠')
    const applicability = details[0]
    assert.equal(Boolean(applicability.props.open), false, '适用范围默认折叠')
    assert.equal(text(find(applicability, (node) => node.type === 'summary')), '全部配置的适用范围（只读）')
    assert.match(text(applicability), /不代表已验证的效果/)
    assert.equal(nodes(applicability).filter((node) => node.type === 'dt').length,
      schema.categories.flatMap((category) => category.items).length, '适用范围保留全部schema项')
    assert.equal(rows(applicability).length, 0, '适用范围只读，不重复生成编辑控件')
    assert.equal(find(applicability, (node) => node.type === 'fieldset'), undefined)
    const custom = allRows.find((node) => node.props.item.key === patrol.PERCEPTION_MODEL_KEY)
    assert.equal(typeof custom.type, 'function')
    assert.equal(allRows.filter((node) => node.props.item.key === patrol.PERCEPTION_MODEL_KEY).length, 1)
    const emptyControl = custom.type({ ...custom.props, item: { ...custom.props.item, value: '' } })
    assert.match(text(emptyControl), /尚未选择模型.*标准识别不需要模型/)
    assert.equal(writes.length, 0)
    modelQuery = { ...modelQuery, data: { ...modelQuery.data,
      models: [{ id: 'synthetic', label: '合成模型', version: '1', usable: true, development: true,
        backend: 'openvino', device: 'CPU', policy_version: 'egg-trial-v1' }],
      selected: { mode: 'eggtrial', model_ref: 'synthetic', ready: true, fingerprint: 'fixed' } } }
    const selectedControl = custom.type({ ...custom.props, item: { ...custom.props.item, value: 'synthetic' } })
    assert.match(text(selectedControl), /推理初始化及识别效果尚未验证/)
    assert.match(text(selectedControl), /开发模型.*分数仅供参考/)
    assert.match(text(selectedControl), /OpenVINO CPU/)
    assert.doesNotMatch(text(selectedControl), /模型已就绪|识别已验证/)
    assert.equal(find(custom.type({ ...custom.props, locked: true }), (node) => node.type === 'select').props.disabled, true)
    assert.match(text(tree), /试验功能与开发参数/)
    assert.ok(allRows.every((node) => node.props.item.key === scaleRetryKey || visibility.isExperimentalConfig(node.props.item.key)))
  }
  if (group === 'safety') {
    assert.equal(actual[0], '截图后端', '截图后端在安全与诊断首项直接可见')
    assert.equal(details.length, 0, '截图后端无需展开高级参数')
    const common = find(tree, (node) => node.type === 'fieldset')
    assert.ok(rows(common).some((node) => node.props.item.key === '截图后端'))
    const policy = rows(common).find((node) => node.props.item.key === patrol.PATROL_FAILURE_POLICY_KEY).props.item
    assert.equal(policy.type, 'drop_down')
    assert.match(policy.desc, /近场接回尚未启用.*传送/)
    assert.deepEqual(policy.option_labels, itemsByKey.get(policy.key).option_labels)
  }
  if (group === 'localization') {
    assert.match(text(tree), /小地图持续定位，证据不足时用大地图复核；地图和航线在巡航页选择/)
    const mask = allRows.find((node) => node.props.item.key === patrol.MINIMAP_MASK_KEY)
    assert.deepEqual([mask.props.item.type, mask.props.item.value, mask.props.item.default], ['bool', false, false])
    assert.ok(details.every((section) => !nodes(section).includes(mask)), '掩膜开关不藏在高级折叠中')
  }
}
assert.equal(visitedKeys.length, 38)
assert.equal(new Set(visitedKeys).size, 38)
assert.equal(writes.length, 0, '切换分类和挂载均不重置参数')

// 模式变化只更新提示，各分类和参数保持可查找，亦不回写原schema。
for (const control of [patrol.PATROL_WASD, patrol.PATROL_CAMERA, '未来转向方式']) {
  for (const scheme of [patrol.PATROL_SCHEME_A, patrol.PATROL_SCHEME_B, patrol.PATROL_SCHEME_C, '未知方案']) {
    const modeSchema = structuredClone(schema)
    const items = modeSchema.categories.flatMap((category) => category.items)
    items.find((item) => item.key === '巡航控制方式').value = control
    items.find((item) => item.key === '镜头导航方案').value = scheme
    const before = structuredClone(modeSchema)
    const frozenModeSchema = freeze(modeSchema)
    query = { data: frozenModeSchema }
    for (const group of ['flight', 'camera', 'localization', 'calibration']) {
      selected = group
      tree = SettingsPage()
      assert.doesNotMatch(text(tree), /当前转向：|导航方案：|WASD 下 A|完整 Autopilot/)
      assert.equal(rows(tree).length, expectedGroups[group].length)
      for (const title of expectedTitles) assert.ok(button(tree, title), `${control}下仍可找到${title}`)
      assert.equal(writes.length, 0)
    }
    assert.deepEqual(frozenModeSchema, before)
  }
}
query = { data: schema }
for (const active of ['enabled', 'running', 'paused', 'preparing']) {
  snapshot[active] = true
  selected = 'camera'
  tree = SettingsPage()
  const fieldsets = nodes(tree).filter((node) => node.type === 'fieldset')
  assert.ok(fieldsets.length > 0)
  assert.ok(
    fieldsets.every((node) => node.props.disabled === true),
    `${active}时锁定所有参数与恢复按钮`,
  )
  assert.ok(find(tree, (node) => node.props?.role === 'status'))
  const summary = find(tree, (node) => node.type === 'summary')
  assert.equal(summary.props.disabled, undefined)
  for (const fieldset of fieldsets) assert.equal(nodes(fieldset).includes(summary), false)
  selected = 'safety'
  tree = SettingsPage()
  const captureFieldset = find(tree, (node) => node.type === 'fieldset' &&
    rows(node).some((row) => row.props.item.key === '截图后端'))
  assert.ok(captureFieldset, `${active}时仍能查看截图后端`)
  assert.equal(captureFieldset.props.disabled, true, `${active}时截图后端复用配置写锁`)
  const aboutButton = button(tree, '关于与诊断')
  assert.equal(aboutButton.props.disabled, undefined)
  aboutButton.props.onClick()
  tree = SettingsPage()
  assert.ok(find(tree, (node) => node.type === 'about'))
  assert.equal(
    find(tree, (node) => node.type === 'fieldset'),
    undefined,
  )
  snapshot[active] = false
}

for (const data of [undefined, { ready: false, hint: '任务元数据未就绪' }, { ready: false, categories: [] }]) {
  query = { data, error: new Error('任务元数据读取失败') }
  selected = 'flight'
  tree = SettingsPage()
  assert.equal(rows(tree).length, 0)
  assert.match(text(tree), /任务元数据读取失败/)
  button(tree, '关于与诊断').props.onClick()
  tree = SettingsPage()
  assert.ok(find(tree, (node) => node.type === 'about'))
}
query = { data: futureSchema }
selected = 'experimental'
tree = SettingsPage()
assert.equal(button(tree, '其他参数'), undefined)
assert.deepEqual(new Set(rows(tree).map((node) => node.props.item.key)), new Set([...expectedGroups.experimental, ...futureKeys]))
const futureDetails = nodes(tree).filter((node) => node.type === 'details')
assert.equal(futureDetails.length, 1, '未知参数不新增高级折叠，仅保留只读适用范围')
assert.equal(text(find(futureDetails[0], (node) => node.type === 'summary')), '全部配置的适用范围（只读）')
assert.equal(Boolean(futureDetails[0].props.open), false)
assert.equal(rows(futureDetails[0]).length, 0)
assert.equal(nodes(futureDetails[0]).filter((node) => node.type === 'dt').length,
  futureSchema.categories.flatMap((category) => category.items).length)
assert.equal(writes.length, 0)

// 设置页仅保留各参数行自己的恢复按钮，不暗中重置巡航页的地图和选线。
assert.equal(button(tree, '恢复全部参数'), undefined)
assert.equal(
  find(tree, (node) => typeof node.type === 'function' && node.type.name === 'ResetAll'),
  undefined,
)
assert.deepEqual(writes, [])
assert.deepEqual(schema, original)
assert.deepEqual(futureSchema, futureOriginal)
console.log('设置页面通过：五组与about独立、默认高级折叠、实验分节、模式不隐藏、运行锁/readonly/恢复行为保留')

// 发现识别的专用选择与模型相邻，仅在实验设置内出现，且不能绕过配置锁。
query = { data: schema }
selected = 'experimental'
const modeNode = (page) => find(page, (node) => typeof node.type === 'function' && node.props.item?.key === patrol.PERCEPTION_MODE_KEY)
const picker = (control) => find(control, (node) => node.type === 'segmented' && node.props['aria-label'] === '发现识别方式')
const displayMode = (node, props = {}) => {
  modeHookIndex = 0
  return node.type({ ...node.props, ...props })
}
const settings = SettingsPage()
const entry = modeNode(settings)
const fieldset = find(settings, (node) => node.type === 'fieldset' && nodes(node).includes(entry))
const twins = nodes(fieldset).filter((node) => [patrol.PERCEPTION_MODE_KEY, patrol.PERCEPTION_MODEL_KEY].includes(node.props.item?.key))
assert.deepEqual(twins.map((node) => node.props.item.key), [patrol.PERCEPTION_MODE_KEY, patrol.PERCEPTION_MODEL_KEY])
const visibleControls = nodes(fieldset).filter((node) => node.props.item)
assert.equal(visibleControls.indexOf(twins[0]) + 1, visibleControls.indexOf(twins[1]))
const standard = displayMode(entry)
assert.equal(picker(standard).props.value, patrol.PERCEPTION_EXISTING)
assert.deepEqual(Array.from(picker(standard).props.options, (option) => option.label), ['标准识别', '同帧对照', '蛋模型试用'])
assert.match(text(standard), /标准识别无需选择模型/)
const shadowItem = { ...entry.props.item, value: patrol.PERCEPTION_SHADOW }
assert.match(text(displayMode(entry, { item: shadowItem })), /同帧对照.*记录差异/)
assert.match(text(displayMode(entry, { item: { ...shadowItem, value: patrol.PERCEPTION_EGG_TRIAL } })), /同一原帧.*降级/)
for (const scheme of [patrol.PATROL_SCHEME_DEFAULT, patrol.PATROL_SCHEME_AA]) {
  assert.ok(picker(displayMode(entry, { scheme })).props.options.every((option) => !option.disabled))
}
for (const scheme of [undefined, patrol.PATROL_SCHEME_LEGACY, patrol.PATROL_SCHEME_RESERVED]) {
  const other = picker(displayMode(entry, { scheme }))
  assert.deepEqual(Array.from(other.props.options, (option) => option.disabled), [false, true, true])
  other.props.onValueChange(patrol.PERCEPTION_EGG_TRIAL)
}
picker(standard).props.onValueChange(patrol.PERCEPTION_EXISTING)
picker(standard).props.onValueChange('unknown')
for (const state of ['enabled', 'running', 'paused', 'preparing']) {
  snapshot[state] = true
  const lockedNode = modeNode(SettingsPage())
  const control = picker(displayMode(lockedNode))
  assert.ok(control.props.options.every((option) => option.disabled))
  control.props.onValueChange(patrol.PERCEPTION_SHADOW)
  snapshot[state] = false
}
for (const toggle of [(busy) => { configBusy = busy }, (busy) => { recognitionMapBusy = busy }, (busy) => { mutationBusy = busy }]) {
  toggle(true)
  const control = picker(displayMode(entry))
  assert.ok(control.props.options.every((option) => option.disabled))
  control.props.onValueChange(patrol.PERCEPTION_SHADOW)
  toggle(false)
}
experimentalUnlocked = false
assert.equal(modeNode(SettingsPage()), undefined)
experimentalUnlocked = true
assert.deepEqual(writes, [], '挂载、无效/锁定选择皆不写入')
let confirmWrite
mutateConfig = (change) => {
  writes.push(change)
  return new Promise((resolve) => { confirmWrite = resolve })
}
const control = picker(displayMode(entry))
control.props.onValueChange(patrol.PERCEPTION_SHADOW)
control.props.onValueChange(patrol.PERCEPTION_EGG_TRIAL)
assert.deepEqual(structuredClone(writes), [{ key: patrol.PERCEPTION_MODE_KEY, value: patrol.PERCEPTION_SHADOW }])
assert.equal(picker(displayMode(entry)).props.value, patrol.PERCEPTION_EXISTING, '已确认值不由控件自行更新')
confirmWrite({ ok: true, readonly: true })
await new Promise(setImmediate)
assert.match(text(displayMode(entry, { item: shadowItem })), /当前会话生效，未写盘/)
healthReadonly = true
mutateConfig = async () => ({ ok: true })
picker(displayMode(entry, { item: shadowItem })).props.onValueChange(patrol.PERCEPTION_EXISTING)
await new Promise(setImmediate)
assert.match(text(displayMode(entry)), /当前会话生效，未写盘/)
healthReadonly = false
mutateConfig = async () => { throw new Error('离线夹具拒绝保存') }
picker(displayMode(entry, { item: shadowItem })).props.onValueChange(patrol.PERCEPTION_EXISTING)
await new Promise(setImmediate)
assert.match(text(displayMode(entry, { item: shadowItem })), /配置保存失败：离线夹具拒绝保存/)
assert.equal(picker(displayMode(entry, { item: shadowItem })).props.value, patrol.PERCEPTION_SHADOW)
assert.deepEqual(schema, original)
console.log('发现识别设置：模型相邻、默认隐藏、导航适用、仅显式保存、保留只读与运行/写入锁')

// AA模块直接消费实际组件；目录只提供说明，选择/恢复通过原配置队列。
const { ConfigWriteQueue } = await load('../src/lib/config-writes.ts')
const moduleDefaults = [
  ['report', 'AA报告发布', 'async', 'legacy'], ['hold', 'AA持键续期', 'before_yaw', 'legacy'],
  ['turn', 'AA转身控制', 'continuous', 'legacy'], ['intake', 'AA发现领取', 'timely', 'legacy'],
  ['localization_shadow', 'AA定位影子', 'off', 'candidate'], ['icon_mask_shadow', 'AA图标掩膜影子', 'off', 'candidate'],
  ['recovery_shadow', 'AA跳变隔离影子', 'off', 'candidate'], ['shell_shadow', 'AA蛋壳复核影子', 'off', 'candidate'],
  ['icon_tracking', 'AA图标时序识别', 'legacy', 'tracked'], ['site_binding', 'AA固定站点绑定', 'legacy', 'catalog'],
  ['scale_retry', scaleRetryKey, 'off', 'guarded'],
]
const variant = (value, extra = {}) => ({
  value, label: value, version: `${value}-v1`, status: 'candidate', available: true,
  expected_score: 1, measured_score: null, benefit: '合成收益', cost: '合成代价',
  evidence: 'SYNTHETIC_EVIDENCE.md', measurement_scope: '仅限合成样本范围', ...extra,
})
const fixedUrl = 'https://example.invalid/source/reference'
const catalog = {
  version: 'synthetic-catalog-v1', score_scale: { min: -2, max: 2, description: '合成评分说明' },
  modules: moduleDefaults.map(([id, key, defaultValue, alternative], index) => ({
    id, key, label: `合成${id}`, default: defaultValue,
    mode: defaultValue === 'off' && key !== scaleRetryKey ? 'shadow' : 'live',
    reason: '合成优化理由', selected: '目录中的旧选择不能使用',
    variants: (key === scaleRetryKey) ? [variant('off', { status: 'baseline' }), variant(alternative)]
      : defaultValue === 'legacy'
      ? [variant('legacy', { status: 'baseline', expected_score: 0 }), variant(alternative),
          variant('unsupported', { available: false, status: 'unsupported' }),
          variant('missing', { runtime_available: false, unavailable_reason: '缺少本地模板' })]
      : defaultValue !== 'off'
      ? [variant('legacy', { expected_score: 0 }), variant(defaultValue, { measured_score: index === 0 ? 2 : null })]
      : [variant('off', { status: 'baseline', expected_score: 0 }),
          variant('candidate', { measured_score: index === 4 ? -2 : 0, status: index === 4 ? 'negative' : 'candidate' }),
          variant('unsupported', { available: false, status: 'unsupported' }),
          variant('missing', { runtime_available: false, unavailable_reason: '缺少本地模板' })],
    history: [{ version: 'old-v1', outcome: '历史失败未作为可用选项' }],
    reference_ids: index === 2 ? ['fixed', 'unsafe', 'other-host', 'moving', 'traversal'] : [],
  })),
  references: [
    { id: 'fixed', title: '固定源码', url: fixedUrl, scope: '机制参考' },
    { id: 'unsafe', title: '不安全', url: 'javascript:alert(1)', scope: '' },
    { id: 'other-host', title: '其他站点', url: fixedUrl.replace('github.com', 'github.com.evil.test'), scope: '' },
    { id: 'moving', title: '动态分支', url: fixedUrl.replace('a'.repeat(40), 'main'), scope: '' },
    { id: 'traversal', title: '路径回退', url: fixedUrl.replace('/test.cs', '/../../test.cs'), scope: '' },
  ],
}
let moduleSchema = structuredClone(schema)
moduleSchema.experiments = catalog
moduleSchema.categories.flatMap((category) => category.items).find((item) => item.key === patrol.PERCEPTION_MODE_KEY).value = 'existing'
for (const module of catalog.modules) {
  const item = moduleSchema.categories.flatMap((category) => category.items).find((item) => item.key === module.key)
  Object.assign(item, { type: 'drop_down', value: module.default, default: module.default,
    options: module.variants.filter((variant) => variant.available).map((variant) => variant.value) })
}
moduleSchema = freeze(moduleSchema)
const moduleOriginal = structuredClone(moduleSchema)
query = { data: moduleSchema }
selected = 'experimental'
tree = SettingsPage()
const cardsSlot = find(tree, (node) => node.type === 'optimization-modules')
assert.equal(cardsSlot.props.catalog, catalog)
assert.equal(cardsSlot.props.items.length, 82)
assert.equal(cardsSlot.props.locked, false)
assert.ok(!nodes(tree).filter((node) => node.type === 'fieldset').some((node) => nodes(node).includes(cardsSlot)))
assert.deepEqual(rows(tree).filter((node) => moduleDefaults.some(([, key]) => key === node.props.item.key))
  .map((node) => node.props.item.key), [scaleRetryKey], '尺度模块保留既有实验回退行，其他模块不重复')
const modulesOnly = visibility.visibleConfigCategories([{ key: 'modules', items: cardsSlot.props.items.filter((item) =>
  moduleDefaults.some(([, key]) => key === item.key)) }], catalog, true)
assert.deepEqual(structuredClone(modulesOnly.map((entry) => entry.key)), ['experimental'])
assert.deepEqual(structuredClone(modulesOnly[0].items.map((entry) => entry.key)), [scaleRetryKey])

let cardState
const cardReact = {
  useRef(initial) {
    const index = cardState.cursor++
    return (cardState.slots[index] ??= { current: initial })
  },
  useState(initial) {
    const state = cardState, index = state.cursor++
    if (!(index in state.slots)) state.slots[index] = initial
    return [state.slots[index], (next) => { state.slots[index] = next }]
  },
}
const cardInstance = () => {
  const state = { cursor: 0, slots: [] }
  return (element) => {
    cardState = state
    state.cursor = 0
    return element.type(element.props)
  }
}
const moduleRequests = []
let busy = false, mapBusy = false, holdWrite = null, nextError = ''
const queue = new ConfigWriteQueue(() => moduleSchema, (next) => { moduleSchema = next }, async (change) => {
  moduleRequests.push(change)
  if (holdWrite) await holdWrite
  if (nextError) { const message = nextError; nextError = ''; throw new Error(message) }
  return { ok: true, readonly: true }
}, () => {})
const enqueue = async (change) => {
  busy = true
  try { return await queue.enqueue(change) } finally { busy = false }
}
const { OptimizationModules } = await load('../src/features/settings/OptimizationModules.tsx', {
  react: cardReact,
  'react/jsx-runtime': { jsx, jsxs: jsx },
  '@/components/ui/badge': { Badge: 'badge' },
  '@/components/ui/button': { Button: 'button' },
  '@/components/ui/select': { Select: 'select' },
  '@/components/ui/switch': { Switch: 'switch' },
  '@/lib/queries': {
    useConfigPending: () => busy, useMapPending: () => mapBusy,
    useConfigSet: () => ({ mutateAsync: (change) => enqueue({ kind: 'set', ...change }), isPending: false }),
    useConfigReset: () => ({ mutateAsync: (key) => enqueue({ kind: 'reset', key }), isPending: false }),
  },
  '@/lib/patrol-state': patrol,
})
const modulesTree = (extra = {}) => OptimizationModules({ catalog, items: moduleSchema.categories.flatMap((category) => category.items), locked: false, ...extra })
const elements = (tree) => nodes(tree).filter((node) => typeof node.type === 'function')
const dropdown = (tree) => find(tree, (node) => node.type === 'select')
const switches = (tree) => nodes(tree).filter((node) => node.type === 'switch')
let renderedModules = modulesTree()
assert.match(text(renderedModules), /收益评分 -2\.\.\+2，已测分数附测量范围/)
assert.match(text(renderedModules), /分数是手工估计，不是自动评分/)
assert.match(text(renderedModules), /仅 AA 生效.*当前未选 AA/)
assert.match(text(renderedModules), /影子模块只记录对照数据，不改变巡航行为/)
assert.equal(elements(renderedModules).length, 11)
assert.match(text(renderedModules), /共 7 项生效模块、4 项影子模块/)
assert.equal(catalog.modules.filter((module) => module.mode === 'live').length, 7)
assert.equal(catalog.modules.filter((module) => module.mode === 'shadow').length, 4)
for (const [index, element] of elements(renderedModules).entries()) {
  const renderCard = cardInstance()
  const card = renderCard(element)
  assert.equal(switches(card).length, 0)
  assert.equal(dropdown(card).props.value, moduleDefaults[index][2])
  assert.match(text(card), /优化理由.*合成优化理由.*收益.*合成收益.*代价.*合成代价/s)
  assert.match(text(card), /范围：仅限合成样本范围/)
  assert.match(text(card), index === 0 ? /已测收益 \+2/ : /已测收益 未测/)
  assert.equal(Boolean(find(card, (node) => node.type === 'details').props.open), false)
  assert.equal(nodes(card).filter((node) => node.type === 'a').length, 0,
    '历史目录即使携带外部参考，也不能重新渲染链接')
  if (index === 3) assert.match(text(card), /当前使用现有识别，此模块不适用/)
  if (element.props.module.id === 'icon_tracking') assert.match(text(card), /蛋和特殊奇波共用同一套连续识别.*仅 AA 生效/)
  if (element.props.module.id === 'site_binding') assert.match(text(card), /关联推测的位置，不是实测坐标.*不同巢穴和特殊奇波不会合并.*仅 AA 生效/)
  const lockedCard = renderCard({ ...element, props: { ...element.props, locked: true } })
  const lockedControl = dropdown(lockedCard)
  assert.equal(lockedControl.props.disabled, true)
  assert.equal(button(lockedCard, '恢复默认').props.disabled, true)
  assert.equal(find(lockedCard, (node) => node.type === 'summary').props.disabled, undefined)
  assert.equal(find(find(lockedCard, (node) => node.type === 'fieldset'), (node) => node.type === 'details'), undefined)
  lockedControl.props.onValueChange(moduleDefaults[index][3])
  button(lockedCard, '恢复默认').props.onClick()
}
assert.equal(moduleRequests.length, 0, '所有模块挂载和运行中点击零写')
const renderCard = cardInstance()
const cardElement = (index = 4) => elements(modulesTree())[index]
let card = renderCard(cardElement())
const option = (value) => dropdown(card).props.options.find((entry) => entry.value === value)
assert.equal(option('candidate').disabled, false, '负收益仍可显式影子选择')
assert.match(option('candidate').label, /负收益/)
assert.equal(option('unsupported').disabled, true)
assert.equal(option('missing').disabled, true)
assert.equal(option('off').disabled, false)
assert.match(text(card), /缺少本地模板/)
dropdown(card).props.onValueChange('unsupported')
dropdown(card).props.onValueChange('missing')
assert.equal(moduleRequests.length, 0)
mapBusy = true
card = renderCard(cardElement())
assert.equal(dropdown(card).props.disabled, true)
dropdown(card).props.onValueChange('candidate')
assert.equal(moduleRequests.length, 0)
mapBusy = false
card = renderCard(cardElement())
let releaseWrite
holdWrite = new Promise((resolve) => { releaseWrite = resolve })
dropdown(card).props.onValueChange('candidate')
dropdown(card).props.onValueChange('candidate')
assert.equal(moduleRequests.length, 1, '同步双击仅写一次')
assert.equal(moduleRequests[0].key, 'AA定位影子')
card = renderCard(cardElement())
assert.equal(dropdown(card).props.value, 'candidate')
assert.equal(dropdown(card).props.disabled, true)
releaseWrite()
holdWrite = null
await new Promise((resolve) => setImmediate(resolve))
card = renderCard(cardElement())
assert.match(text(card), /已测收益 -2.*范围：仅限合成样本范围/s)
assert.match(text(card), /实测为负收益，不建议启用.*仍可显式选择作对照/s)
assert.match(text(card), /当前会话生效，未写盘/)
button(card, '恢复默认').props.onClick()
await new Promise((resolve) => setImmediate(resolve))
assert.deepEqual(structuredClone(moduleRequests[1]), { kind: 'reset', key: 'AA定位影子' })
card = renderCard(cardElement())
assert.equal(dropdown(card).props.value, 'off')
nextError = '合成保存拒绝'
dropdown(card).props.onValueChange('candidate')
await new Promise((resolve) => setImmediate(resolve))
card = renderCard(cardElement())
assert.equal(dropdown(card).props.value, 'off', '失败回滚不读目录selected')
assert.match(text(card), /选择保存失败.*合成保存拒绝/s)
for (const value of ['unknown', 'missing', 'candidate']) {
  const element = cardElement(5)
  const saved = cardInstance()({ ...element, props: { ...element.props, item: { ...element.props.item, value } } })
  assert.equal(dropdown(saved).props.value, value)
  if (value === 'unknown') assert.match(text(saved), /已保存的选择.*请重新选择/)
  if (value === 'missing') assert.match(text(saved), /缺少本地模板.*当前选择会保留/s)
  if (value === 'candidate') assert.match(text(saved), /已测收益 0/)
}
const noItem = cardInstance()({ ...cardElement(), props: { ...cardElement().props, item: undefined } })
assert.equal(dropdown(noItem).props.value, undefined, '缺配置项不能用目录default假装已选')
assert.equal(dropdown(noItem).props.disabled, true)
assert.equal(OptimizationModules({ items: [], locked: false }), null)
assert.equal(moduleRequests.length, 3)
for (const id of ['icon_tracking', 'site_binding']) {
  const index = catalog.modules.findIndex((module) => module.id === id)
  const [, key, defaultValue, alternative] = moduleDefaults[index]
  const renderNewCard = cardInstance()
  const element = () => ({ ...cardElement(index), props: { ...cardElement(index).props, existingRecognition: false } })
  let newCard = renderNewCard(element())
  assert.match(text(newCard), /同一原帧融合.*同帧对照不改正式发现.*降级/s)
  assert.equal(dropdown(newCard).props.disabled, false, '不适用组合仍可保存选择')
  assert.equal(dropdown(newCard).props.value, 'legacy', `${id}不自动启用`)
  const before = moduleRequests.length
  for (const value of ['unsupported', 'missing', 'unknown']) dropdown(newCard).props.onValueChange(value)
  assert.equal(moduleRequests.length, before, `${id}不可用/未知变体不能写入`)
  dropdown(newCard).props.onValueChange(alternative)
  await new Promise((resolve) => setImmediate(resolve))
  newCard = renderNewCard(element())
  assert.equal(dropdown(newCard).props.value, alternative)
  assert.deepEqual(structuredClone(moduleRequests.at(-1)), { kind: 'set', key, value: alternative })
  assert.match(text(newCard), /当前会话生效，未写盘/)
  button(newCard, '恢复默认').props.onClick()
  await new Promise((resolve) => setImmediate(resolve))
  newCard = renderNewCard(element())
  assert.equal(dropdown(newCard).props.value, defaultValue)
  assert.deepEqual(structuredClone(moduleRequests.at(-1)), { kind: 'reset', key })
  nextError = '新增模块保存拒绝'
  dropdown(newCard).props.onValueChange(alternative)
  await new Promise((resolve) => setImmediate(resolve))
  newCard = renderNewCard(element())
  assert.equal(dropdown(newCard).props.value, 'legacy', `${id}失败回滚`)
  assert.match(text(newCard), /选择保存失败.*新增模块保存拒绝/s)
  const savedUnavailable = cardInstance()({ ...element(), props: { ...element().props,
    item: { ...element().props.item, value: 'missing' } } })
  assert.equal(dropdown(savedUnavailable).props.value, 'missing')
  assert.match(text(savedUnavailable), /缺少本地模板.*当前选择会保留/s)
}
assert.equal(moduleRequests.length, 9)
const reducedCatalog = { ...catalog, modules: [catalog.modules[9], catalog.modules[4]] }
const reduced = modulesTree({ catalog: reducedCatalog })
assert.equal(elements(reduced).length, 2, '卡片数量与顺序只取registry')
assert.equal(elements(reduced)[0].props.module.id, 'site_binding')
assert.match(text(reduced), /共 1 项生效模块、1 项影子模块/)
assert.deepEqual(schema, original)
assert.deepEqual(moduleOriginal.categories, structuredClone(moduleSchema.categories), '局部恢复与失败回滚后完整配置保持原样')
console.log('AA模块卡通过：82项保留、11卡（7 live/4 shadow）、无全局升降模块、显式写入/锁定/回滚及旧模块行为保留')
