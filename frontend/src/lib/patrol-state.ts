import type {
  ConfigItem,
  ConfigSchema,
  GateRow,
  HealthStatus,
  MapSummary,
  PerceptionModelsResponse,
  Route,
  RouteStoreResponse,
  Snapshot,
} from './types'

export const isTaskActive = (snapshot: Pick<Snapshot, 'enabled' | 'running' | 'paused' | 'preparing'>) =>
  snapshot.enabled || snapshot.running || snapshot.paused || snapshot.preparing === true

/** 未收到有效门控结果，或本次刷新失败时，不能使用空数组推导“全部通过”。 */
export function summarizeGates(rows: GateRow[] | undefined, pending: boolean, error: Error | null) {
  if (error) return { status: 'error', title: '环境检查读取失败', detail: error.message }
  if (pending) return { status: 'loading', title: '正在检查环境…', detail: '等待后端检查结果' }
  if (!rows?.length) return { status: 'empty', title: '环境检查尚无结果', detail: '未确认通过，请等待或重新检查' }
  const failed = rows.filter((row) => !row.ok)
  if (failed.length)
    return {
      status: 'failed',
      title: `${failed.length} 项环境检查未通过`,
      detail: failed.map((row) => row.name).join('、'),
    }
  return { status: 'passed', title: '环境检查全部通过', detail: `${rows.length} 项检查已通过` }
}

export const PATROL_STEER_KEY = '巡航控制方式'
export const PATROL_SCHEME_KEY = '镜头导航方案'
export const PATROL_CALIBRATION_KEY = '校准策略'
export const PATROL_HYBRID = '大地图+小地图'
export const PATROL_MINIMAP = '仅小地图'
export const PATROL_BACKGROUND_KEY = '后台运行（实验）'
export const PATROL_TWO_STAGE_KEY = 'B大角两阶段转向'
export const PATROL_RECOVERY_KEY = 'B预测偏航恢复'
export const PATROL_WASD = '固定镜头 WASD'
export const PATROL_CAMERA = '转镜头 + W（实验）'
export const PATROL_SCHEME_A = '现行方案 A（稳定）'
export const PATROL_SCHEME_B = '全新方案 B Autopilot（实验）'
export const PATROL_SCHEME_C = '方案 C Autopilot+LoFTR（需 NVIDIA CUDA，预留）'
export const PATROL_SCHEME_AA = '方案 AA Autopilot（及时领取实验）'

// 历史默认用于基准导航执行分流，不能随产品默认一起更换。
export const PATROL_SCHEME_DEFAULT = PATROL_SCHEME_B
export const PATROL_PRODUCT_DEFAULT = PATROL_SCHEME_AA
export const PATROL_SCHEME_RESERVED = PATROL_SCHEME_C
export const PATROL_SCHEME_LEGACY = PATROL_SCHEME_A
export const PATROL_LEGACY_KEY = '启用旧版方案C'
export const MAP_EXPLORATION_KEY = '地图探索偏好'
export const MINIMAP_MASK_KEY = '小地图图标遮挡掩膜'
export const TAKEOFF_MODE_KEY = '起飞方式'
export const TAKEOFF_CONFIRMED_KEY = '_起飞方式已确认'
export const PATROL_FAILURE_POLICY_KEY = '航线失败处理'
export const SCHEME_LABELS: Record<string, string> = {
  [PATROL_SCHEME_DEFAULT]: '基准导航',
  [PATROL_PRODUCT_DEFAULT]: '推荐导航',
  [PATROL_SCHEME_RESERVED]: '预留导航',
  [PATROL_SCHEME_LEGACY]: '已停用导航',
}
export const schemeLabel = (raw: unknown) => SCHEME_LABELS[String(raw)] ?? '未知导航'

export interface PatrolNavigationConfig {
  steer?: unknown
  background?: unknown
  twoStage?: unknown
  recovery?: unknown
  calibration?: ConfigItem
}

/** 推荐导航不暗改不兼容的现有配置。 */
export function patrolAaProblem(config: PatrolNavigationConfig) {
  if (config.steer !== PATROL_CAMERA) return '推荐导航仅支持前台镜头转向＋W；WASD 固定镜头可在实验性选项解锁后使用基准导航'
  if (config.background !== false) return '推荐导航仅支持前台运行，请先关闭后台运行'
  if (config.twoStage !== false || config.recovery !== false)
    return '推荐导航与已保存的旧转向实验不兼容，请先关闭旧实验后重试'
  if (!config.calibration || ![PATROL_HYBRID, PATROL_MINIMAP].includes(String(config.calibration.value)) ||
      !config.calibration.options.includes(String(config.calibration.value)))
    return '推荐导航仅支持“大地图+小地图”或“仅小地图”，请明确选择支持的定位方式'
  return ''
}

/** 只投影可选入口；未解锁保留已保存值，由警告与显式按钮处理。旧版永不再提供入口。 */
export function patrolControlOptions(item: ConfigItem | undefined, experimentalUnlocked = false, navigation?: PatrolNavigationConfig) {
  const options = item?.key === PATROL_SCHEME_KEY
    ? [PATROL_PRODUCT_DEFAULT, ...(experimentalUnlocked ? [PATROL_SCHEME_DEFAULT, PATROL_SCHEME_RESERVED] : [])]
        .filter((value) => item.options.includes(value))
    : item?.key === PATROL_STEER_KEY
      ? [PATROL_CAMERA, PATROL_WASD, ...item.options.filter((value) => value !== PATROL_CAMERA && value !== PATROL_WASD)]
          .filter((value) => item.options.includes(value))
      : (item?.options ?? [])
  return options.map((value) => {
    if (item?.key === PATROL_STEER_KEY) {
      if (value === PATROL_CAMERA) return { value, label: '镜头转向 + W', hint: '默认推荐：前台镜头转向与前进', disabled: false }
      if (value === PATROL_WASD) return { value, label: 'WASD 固定镜头', hint: '实验基准导航支持，推荐导航暂不支持', disabled: false }
    }
    if (item?.key === PATROL_SCHEME_KEY) {
      if (value === PATROL_SCHEME_DEFAULT) return { value, label: '基准导航', hint: '实验性导航，支持镜头转向与 WASD 固定镜头', disabled: false }
      if (value === PATROL_PRODUCT_DEFAULT) {
        const problem = navigation ? patrolAaProblem(navigation) : ''
        return { value, label: '推荐导航', hint: problem || schemeLabel(value), disabled: Boolean(problem) }
      }
      if (value === PATROL_SCHEME_RESERVED) return { value, label: '预留导航', hint: '预留，暂不可用', disabled: true }
    }
    return { value, label: value, hint: '当前界面不支持此选项', disabled: true }
  })
}

export function patrolNavigationProblem(steer: ConfigItem | undefined, scheme: ConfigItem | undefined, _legacyEnabled = false,
  navigation?: PatrolNavigationConfig) {
  void _legacyEnabled // 兼容旧调用签名；旧版导航已停用，不再读取此开关。
  if (!steer) return '转向控制不可用：任务配置缺少转向控制项'
  if (![PATROL_WASD, PATROL_CAMERA].includes(String(steer.value)) || !steer.options.includes(String(steer.value)))
    return '转向控制不可用：无法确认当前选择'
  if (!scheme) return '导航不可用：任务配置缺少导航选择项'
  if (scheme.value === PATROL_SCHEME_RESERVED) return '预留导航暂不可用，请切换到推荐导航'
  if (scheme.value === PATROL_SCHEME_LEGACY)
    return '已保存的旧版导航已停用，请明确切换到推荐导航'
  if (
    ![PATROL_SCHEME_DEFAULT, PATROL_PRODUCT_DEFAULT].includes(String(scheme.value)) ||
    !scheme.options.includes(String(scheme.value))
  )
    return '导航不可用：无法确认当前选择'
  if (scheme.value === PATROL_PRODUCT_DEFAULT) return patrolAaProblem({ ...navigation, steer: steer.value })
  return ''
}

export const PERCEPTION_MODE_KEY = '发现识别方式'
export const PERCEPTION_MODEL_KEY = '发现识别模型'
export const PERCEPTION_EXISTING = 'existing'
export const PERCEPTION_SHADOW = 'shadow'
export const PERCEPTION_EGG_TRIAL = 'eggtrial'
export const PERCEPTION_LABELS: Record<string, string> = {
  [PERCEPTION_EXISTING]: '标准识别',
  [PERCEPTION_SHADOW]: '同帧对照',
  [PERCEPTION_EGG_TRIAL]: '蛋模型试用',
}

export function perceptionControlOptions(item: ConfigItem | undefined, scheme: unknown) {
  return [PERCEPTION_EXISTING, PERCEPTION_SHADOW, PERCEPTION_EGG_TRIAL].map((value) => ({
    value,
    label: PERCEPTION_LABELS[value],
    hint: value === PERCEPTION_EXISTING ? '默认，沿用现有发现识别'
      : scheme === PATROL_SCHEME_DEFAULT || scheme === PATROL_SCHEME_AA ? '实验性选项，仅使用本地 OpenVINO CPU 模型'
      : '发现识别试验仅支持推荐导航或实验基准导航',
    disabled: !item?.options.includes(value) || (value !== PERCEPTION_EXISTING && scheme !== PATROL_SCHEME_DEFAULT && scheme !== PATROL_SCHEME_AA),
  }))
}

interface StartQuery<T> {
  data?: T
  isPending?: boolean
  error?: Error | null
}

/** 只限制实验方式；旧配置缺键等同标准识别，模型缺失不阻断默认链路。 */
export function perceptionStartProblem(mode: unknown, reference: unknown, scheme: unknown,
  models?: StartQuery<PerceptionModelsResponse>) {
  if (mode === PERCEPTION_EXISTING) return ''
  if (mode !== PERCEPTION_SHADOW && mode !== PERCEPTION_EGG_TRIAL) return '发现识别方式未知，请明确选择标准识别或实验方式'
  if (scheme !== PATROL_SCHEME_DEFAULT && scheme !== PATROL_SCHEME_AA) return '发现识别试验仅支持推荐导航或实验基准导航，请先切换导航'
  if (typeof reference !== 'string' || !reference) return '请在设置的实验性选项中明确选择发现识别模型'
  if (models?.error) return `模型状态读取失败：${models.error.message}`
  if (!models || models.isPending || !models.data) return '正在核对本地模型文件…'
  const selected = models.data.selected
  if (selected.mode !== mode || selected.model_ref !== reference) return '模型选择已变化，等待状态刷新'
  if (!selected.ready || !selected.fingerprint) return selected.reason || '本地模型文件未通过校验，请在实验性选项中检查'
  const model = models.data.models.find((row) => row.id === reference)
  if (!model?.usable) return model?.reason || '选中的本地模型不可用'
  return ''
}

export function patrolPerceptionState(schema?: ConfigSchema, models?: StartQuery<PerceptionModelsResponse>) {
  const items = schema?.categories?.flatMap(category => category.items) ?? []
  const item = items.find(entry => entry.key === PERCEPTION_MODE_KEY)
  const mode = item ? item.value : PERCEPTION_EXISTING
  const reference = items.find(entry => entry.key === PERCEPTION_MODEL_KEY)?.value
  const scheme = items.find(entry => entry.key === PATROL_SCHEME_KEY)?.value
  return {
    mode, reference, scheme,
    problem: perceptionStartProblem(mode, reference, scheme, models),
    fingerprint: mode !== PERCEPTION_EXISTING ? models?.data?.selected.fingerprint ?? null : null,
  }
}

export type PatrolFlightMode = 'legacy' | 'recorded_follow'

/** 根据当前勾选线路自动决定执行方式：单选带输入轨的录制线路走跟飞，其余走普通巡航。 */
export function resolvePatrolFlightMode(selected: unknown, stored: Route[]): PatrolFlightMode {
  if (!Array.isArray(selected) || selected.length !== 1 || typeof selected[0] !== 'string' || !selected[0])
    return 'legacy'
  const route = stored.find(entry => entry.id === selected[0])
  return route?.input_track ? 'recorded_follow' : 'legacy'
}

/** 跟飞不从空勾选、全库或录制编辑草稿推断目标。 */
export function selectedRecordedFollowRoute(selected: unknown, stored: Route[]) {
  if (!Array.isArray(selected) || selected.length !== 1 || typeof selected[0] !== 'string' || !selected[0])
    return { problem: '跟飞需要明确勾选一条已保存的录制航线（这里只能选一条）' }
  const route = stored.find(entry => entry.id === selected[0])
  if (!route) return { problem: '所选航线不在当前已保存的航线库中，请重新选择' }
  if (!route.input_track) return { problem: '所选航线没有完整录制输入轨，不能跟飞' }
  return { route, problem: '' }
}

export interface PatrolStartContext {
  snapshot: Pick<Snapshot, 'enabled' | 'running' | 'paused' | 'preparing' | 'recording_active' | 'recovery' | 'recovery_reason'>
  connected: boolean
  mapId: string
  page?: string
  flightMode?: PatrolFlightMode
  schema: StartQuery<ConfigSchema>
  health: StartQuery<HealthStatus>
  maps: StartQuery<MapSummary[]>
  routes: StartQuery<RouteStoreResponse>
  gates: StartQuery<{ rows: GateRow[] }>
  perceptionModels?: StartQuery<PerceptionModelsResponse>
  configPending: boolean
  mapPending: boolean
  commandPending: boolean
  conversionProblem: string
}

/** 渲染与点击/await 后共用门控，准备期间由调用方显式声明自身写入。 */
export interface PatrolStartWrite {
  before: unknown
  after: unknown
}

/** 只归一化本次已明确请求的写入；不以新的token覆盖初始上下文。 */
export function patrolStartState(context: PatrolStartContext, ownWrites: Record<string, PatrolStartWrite> = {}) {
  const { snapshot, connected, mapId, schema, health, maps, routes, gates } = context
  const items = schema.data?.categories?.flatMap((category) => category.items) ?? []
  const item = (key: string) => items.find((entry) => entry.key === key)
  const calibration = item(PATROL_CALIBRATION_KEY)
  const aaSelected = item(PATROL_SCHEME_KEY)?.value === PATROL_SCHEME_AA
  const { problem: perceptionProblem, fingerprint: perceptionFingerprint } = patrolPerceptionState(schema.data, context.perceptionModels)
  const optimizationModules = aaSelected ? (schema.data?.experiments?.modules ?? []).map((module) => ({
    module,
    variant: module.variants.find((variant) => variant.value === item(module.key)?.value),
  })) : []
  const optimizationProblem = (() => {
    for (const { module, variant } of optimizationModules) {
      if (!variant) return `导航模块「${module.label}」的当前变体未知，请在实验性选项中明确选择`
      if (variant.available === false || variant.runtime_available === false)
        return `导航模块「${module.label}」不可用：${variant.unavailable_reason || '当前变体尚未支持或缺少本地资源'}；请在实验性选项中调整`
    }
    return ''
  })()
  const requiredCalibration = aaSelected
    ? String(calibration?.value ?? '') : PATROL_HYBRID
  const map = maps.data?.find((entry) => entry.id === mapId)
  const configuredMap = item('地图')?.value
  const mode = runtimePresentation(health.data?.simulate)
  const gate = summarizeGates(gates.data?.rows, gates.isPending === true, gates.error ?? null)
  const selection = summarizeRoutes(
    item('运行模式')?.value,
    item('扫描方式')?.value,
    item('巡航航线')?.value,
    routes.data?.route_store?.routes ?? [],
  )
  const following = context.flightMode === 'recorded_follow'
  const follow = following ? selectedRecordedFollowRoute(item('巡航航线')?.value, routes.data?.route_store?.routes ?? []) : undefined
  const problem = (() => {
    if (snapshot.recording_active) return '手飞录制进行中，请先到航线页停止录制，再开始巡航'
    if (isTaskActive(snapshot)) return '任务已启用，请停止后再开始'
    if (context.page && context.page !== 'patrol') return '页面已切换，请返回巡航页重新开始'
    if (context.conversionProblem) return context.conversionProblem
    if (!connected) return '未连接后端'
    if (context.commandPending) return '正在提交任务操作，请稍候'
    if (health.error) return `运行模式读取失败：${health.error.message}`
    if (mode.kind === 'unknown') return mode.hint
    if (schema.error) return `任务配置读取失败：${schema.error.message}`
    if (!schema.data?.ready) return '等待任务配置'
    if (context.mapPending) return '正在更新地图，请稍候'
    if (context.configPending) return '正在保存配置，请稍候'
    if (maps.isPending) return '正在读取地图目录…'
    if (maps.error) return `地图目录读取失败：${maps.error.message}`
    if (!maps.data?.length) return '尚未导入地图'
    if (!map) return '地图信息尚未就绪'
    if (!item('地图') || (configuredMap !== mapId && configuredMap !== map.name))
      return `当前查看地图与任务地图「${String(configuredMap ?? '未知')}」不一致，请在地图菜单中设为执行地图`
    if (gate.status !== 'passed') return gate.title
    if (routes.isPending) return '正在读取当前航线库'
    if (routes.error) return `航线库读取失败：${routes.error.message}`
    if (schema.data.route_options_error) return `航线选项读取失败：${schema.data.route_options_error}`
    if (following) {
      if (mode.kind === 'real' && health.data?.readonly === true) return '只读模式不能启动录制跟飞'
      if (routes.data?.ok !== true) return '已保存的航线库尚未确认'
      if (item('运行模式')?.value !== '全地图巡航' || item('扫描方式')?.value !== '航点位巡航')
        return '录制跟飞只支持全地图的航点位巡航模式，请先切换为航线巡航'
      if (item(PATROL_BACKGROUND_KEY)?.value === true) return '录制跟飞只支持前台，请关闭后台运行'
      if (follow?.problem) return follow.problem
    } else if (selection.error) return selection.error
    const navigationProblem = patrolNavigationProblem(item(PATROL_STEER_KEY), item(PATROL_SCHEME_KEY), item(PATROL_LEGACY_KEY)?.value === true,
      { background: item(PATROL_BACKGROUND_KEY)?.value, twoStage: item(PATROL_TWO_STAGE_KEY)?.value,
        recovery: item(PATROL_RECOVERY_KEY)?.value, calibration })
    if (navigationProblem) return navigationProblem
    if (optimizationProblem) return optimizationProblem
    if (perceptionProblem) return perceptionProblem
    if (item('后台运行（实验）')?.value === true && item(PATROL_STEER_KEY)?.value !== PATROL_WASD)
      return '后台运行首版仅支持固定镜头 WASD，镜头转向模式不能启动'
    if (item(PATROL_SCHEME_KEY)?.value !== PATROL_SCHEME_AA && (!calibration || !calibration.options.includes(PATROL_HYBRID)))
      return '混合定位不可用：任务配置缺少校准策略或大地图+小地图选项'
    return ''
  })()
  const token = JSON.stringify({
    connected,
    active: isTaskActive(snapshot),
    recording: snapshot.recording_active === true,
    mapId,
    page: context.page,
    flightMode: context.flightMode,
    map,
    taskMap: schema.data?.map_id,
    simulate: health.data?.simulate,
    readonly: health.data?.readonly,
    schemaReadonly: schema.data?.readonly,
    perceptionFingerprint,
    // 选择仍由完整 items 绑定；只补选中变体身份/可用性，不让评分、证据或查询时刻扰动准备。
    optimizationModules: optimizationModules.map(({ module, variant }) => ({
      key: module.key,
      version: variant?.version ?? null,
      available: Boolean(variant) && variant?.available !== false,
      runtimeAvailable: Boolean(variant) && variant?.runtime_available !== false,
    })),
    items: items.map(({ key, value, options }) => ({
      key,
      value: ownWrites[key] && JSON.stringify(value) === JSON.stringify(ownWrites[key].after)
        ? ownWrites[key].before
        : value,
      options,
    })),
    routes: routes.data?.route_store,
    gates: gates.data?.rows,
  })
  return { problem, token, calibration, requiredCalibration, selection, followRoute: follow?.route, mode, perceptionProblem, perceptionFingerprint }
}

/** 失败恢复只认本次会话的引擎快照，不从已选航线或上次结果推断。 */
export function patrolRecoveryState(context: PatrolStartContext, mode: ReturnType<typeof runtimePresentation>['kind']) {
  const { snapshot, schema, mapId } = context
  const recovery = snapshot.recovery
  const item = schema.data?.categories?.flatMap((category) => category.items)
    .find((entry) => entry.key === PATROL_FAILURE_POLICY_KEY)
  const problem = (() => {
    if (mode === 'demo') return '界面演示不支持失败航线恢复'
    if (!context.connected || mode !== 'real') return '等待后端确认可恢复的航线'
    if (snapshot.recovery_reason) return snapshot.recovery_reason
    if (!recovery?.token) return '本次会话没有可安全重试的失败航线'
    if (recovery.map_id !== mapId) return '失败航线不在当前查看的地图，切回对应地图后再试'
    if (item && item.value !== recovery.policy) return '航线失败处理已变化，等待恢复状态刷新'
    if (recovery.execution !== 'teleport') return '当前恢复方式不受支持'
    return ''
  })()
  const key = recovery && JSON.stringify([
    recovery.token, recovery.map_id, recovery.route_id, recovery.policy, recovery.execution,
    recovery.waypoint, recovery.skipped_altitudes,
  ])
  return { recovery, problem, key }
}

/** 旧配置仍由后端兼容；新界面只允许用户明确切换后启动航线巡航。 */
export function legacyPatrolMode(mode: unknown, scan: unknown) {
  const values: string[] = []
  if (typeof mode === 'string' && mode.includes('录制')) values.push(`运行模式「${mode}」`)
  if (typeof scan === 'string' && scan.includes('奇波')) values.push(`扫描方式「${scan}」`)
  return values.join('、')
}

/** 只描述真实引擎既有的规划约定，不在前端重做路径规划。 */
export function summarizeRoutes(mode: unknown, scan: unknown, selected: unknown, stored: Route[]) {
  const result = (routes: Route[], description: string, error = '') => ({
    routes,
    count: routes.length,
    waypoints: routes.reduce((n, route) => n + route.waypoints.length, 0),
    description,
    error,
  })
  const legacy = legacyPatrolMode(mode, scan)
  if (legacy) return result([], '旧模式不能在新界面启动', `当前配置为${legacy}，请先切换为航线巡航`)
  if (mode !== '全地图巡航') return result([], '运行模式未就绪', '无法确认运行模式')
  if (scan !== '航点位巡航') return result([], '扫描方式未就绪', '无法确认扫描方式')
  if (!Array.isArray(selected) || selected.some((id) => typeof id !== 'string'))
    return result([], '航线选择格式无效', '航线选择必须是 ID 列表')
  const ids = new Set(selected)
  const unknown = [...ids].filter((id) => !stored.some((route) => route.id === id))
  if (unknown.length) return result([], '存在不可用航线', `航线不在当前地图中：${unknown.join('、')}`)
  if (!ids.size) return result([], '未勾选航线', '请先勾选至少一条航线')
  const byId = new Map(stored.map((route) => [route.id, route]))
  const routes = selected.map((id) => byId.get(id)).filter((r): r is Route => Boolean(r))
  return result(
    routes,
    `已选 ${routes.length} 条航线 · ${routes.reduce((n, route) => n + route.waypoints.length, 0)} 个航点`,
  )
}

/** 必须由后端明确声明模式；旧后端缺字段时不能把演示误标为真实引擎。 */
export function runtimePresentation(simulate: unknown) {
  if (simulate === true)
    return {
      kind: 'demo' as const,
      title: '界面演示 · 未连接游戏',
      startLabel: '运行界面演示',
      hint: '此入口仅演示暂停、继续和停止，不会切换游戏、执行所选航线或生成扫描结果。',
    }
  if (simulate === false)
    return {
      kind: 'real' as const,
      title: '真实游戏引擎',
      startLabel: '开始巡航',
      hint: '启动前请确认游戏窗口与运行检查。',
    }
  return {
    kind: 'unknown' as const,
    title: '尚未确认运行模式',
    startLabel: '等待确认运行模式',
    hint: '后端未返回明确运行模式；请重启当前后端，确认后才能启动。',
  }
}

/** 即使连到旧Mock后端，也不把其随机地名/统计显示成游戏遥测。 */
export function displayRuntimeInfo(info: Snapshot['info'], simulate: unknown): Snapshot['info'] {
  const mode = runtimePresentation(simulate)
  return mode.kind === 'real' ? info : { 运行模式: mode.title, 状态说明: mode.hint }
}
