import { useEffect, useRef, useState } from 'react'
import { MANUAL_POLL_MS, ManualPoseGate } from './manual-observation'
import { useIsMutating, useMutation, useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query'
import { create } from 'zustand'
import { api, ApiError } from './api'
import { confirmAction } from './dialogs'
import { defaultSmoothing, previewOptions } from './recording'
import type { ManualPose, ManualRecording, ObservationView } from './types'
import { readObservationWindow, OBSERVATION_POLL_MS } from './observations'
import { isTaskActive, patrolPerceptionState, selectedRecordedFollowRoute, PERCEPTION_MODE_KEY, PERCEPTION_MODEL_KEY, PERCEPTION_EXISTING } from './patrol-state'
import { mapReadiness, readReadyMap } from './map-readiness'
import { isLiveViewer, viewerRefreshInterval } from './live-state'
import { useRefreshCycle } from './useRefreshCycle'
import { useEngine } from '@/stores/engine'
import { useUi } from '@/stores/ui'
import { useRouteDraft } from '@/stores/routeDraft'
import { ConfigWriteQueue, type ConfigValue } from './config-writes'
import type {
  AppearanceSettings,
  ConfigItem,
  ConfigSchema,
  ConfigWriteResponse,
  TakeoffMode,
  EngineCommand,
  HealthStatus,
  PerceptionModelsResponse,
  RouteStoreResponse,
  MapUploadFile,
  MapImportResponse,
  Route,
  RecordedVerticalChange,
  MapSummary,
} from './types'

/* 所有 REST 读取集中在这里，组件不直接 fetch。 */

// 只读纯投影，不以整条鼠标时间线生成查询缓存键。工作台持有取消信号与草稿身份。
export const previewSavedShape = api.savedShape
export const checkPlayback = api.playbackCheck
export const previewRecordedEdit = api.recordedEditPreview

/** 删点、拖点与区间精简共用一次服务端派生；回执前始终保留原草稿。 */
export function useRecordedEdit(mid: string) {
  return useMutation({ mutationKey: ['recorded-edit-preview'], retry: false,
    mutationFn: async ({ route, candidate }: { route: Route; candidate: Route }) => {
      const guard = () => {
        const ui = useUi.getState(), draft = useRouteDraft.getState()
        if (ui.mapId !== mid || ui.page !== 'routes' || ui.recordingGuide || draft.route !== route ||
            draft.saving || isTaskActive(useEngine.getState().snapshot) || useEngine.getState().snapshot.recording_active)
          throw new Error('草稿或任务状态已变化，请重新编辑。')
      }
      guard()
      useRouteDraft.getState().setSaving(true)
      try {
        const result = await api.recordedEditPreview(mid, route, candidate)
        useRouteDraft.getState().setSaving(false)
        guard()
        if (!result.source_digest || result.route.recorded_edit?.source_digest !== result.source_digest ||
            !useRouteDraft.getState().applyRecordedRoute(route, result.route)) throw new Error('派生结果未确认，草稿已保留。')
        return result
      } finally { useRouteDraft.getState().setSaving(false) }
    },
  })
}

const recordedVerticalKey = ['recorded-vertical-preview'] as const
export const useRecordedVerticalPending = () => useIsMutating({ mutationKey: recordedVerticalKey }) > 0

export function useRecordedVertical(mid: string) {
  const qc = useQueryClient()
  return useMutation({ mutationKey: recordedVerticalKey, retry: false,
    mutationFn: async ({ route, change, signal }: { route: Route; change: RecordedVerticalChange; signal: AbortSignal }) => {
      const controller = new AbortController()
      const requestSignal = AbortSignal.any([controller.signal, signal])
      const observe = () => {
        const ui = useUi.getState(), draft = useRouteDraft.getState(), { snapshot } = useEngine.getState()
        if (ui.mapId !== mid || ui.page !== 'routes' || ui.routeMode !== 'record' || !ui.panelOpen || ui.recordingGuide ||
            draft.route !== route || draft.saving || Object.keys(draft.numericEdits).length ||
            isTaskActive(snapshot) || snapshot.recording_active || qc.isMutating({ mutationKey: recordedFollowKey }))
          controller.abort(new Error('草稿或任务状态已变化，请重新编辑。'))
      }
      const stop = [useUi.subscribe(observe), useRouteDraft.subscribe(observe), useEngine.subscribe(observe)]
      try {
        observe()
        requestSignal.throwIfAborted()
        const result = await api.recordedVerticalPreview(mid, route, change, requestSignal)
        observe()
        requestSignal.throwIfAborted()
        if (result?.ok !== true || !useRouteDraft.getState().applyRecordedVertical(route, result.route))
          throw new Error('后端未确认升降编辑，草稿已保留。')
      } catch (error) {
        requestSignal.throwIfAborted()
        throw error
      } finally {
        stop.forEach(unsubscribe => unsubscribe())
      }
    },
  })
}

export const useUiPreferences = () => useQuery({
  queryKey: ['ui-preferences'], queryFn: api.uiPreferences, retry: false, staleTime: 10_000,
})
export function useUiPreferencesSet() {
  const qc = useQueryClient()
  return useMutation({ mutationKey: ['ui-preferences-write'], retry: false,
    mutationFn: async (patch: Parameters<typeof api.setUiPreferences>[0]) => {
      if (isTaskActive(useEngine.getState().snapshot) || useEngine.getState().snapshot.recording_active) throw new Error('请停止任务后修改偏好。')
      return await api.setUiPreferences(patch) // readonly 返回本会话覆盖，不能冒充持久写入。
    },
    onSuccess: result => qc.setQueryData(['ui-preferences'], result),
  })
}

const specialKiboAlarmKey = ['special-kibo-alarm']
export const useSpecialKiboAlarm = () => useQuery({
  queryKey: specialKiboAlarmKey, queryFn: api.specialKiboAlarm, retry: false,
})

export function useSpecialKiboAlarmSet() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (value: boolean | File | 'default') => typeof value === 'boolean' ? api.setSpecialKiboAlarm(value)
      : value === 'default' ? api.resetSpecialKiboAlarmSound() : api.setSpecialKiboAlarmSound(value),
    onSuccess: result => qc.setQueryData(specialKiboAlarmKey, result),
  })
}

export function useManualObservation(mid: string) {
  const hudPref = useUi(s => s.persistentCoordinates)
  const scanPref = useUi(s => s.persistentScan)
  const preference = hudPref || scanPref
  const connected = useEngine(s => s.connected)
  const busy = useEngine(s => isTaskActive(s.snapshot) || s.snapshot.recording_active === true || s.snapshot.phase === '正在停止…')
  const recordingGuide = useUi(s => s.recordingGuide)
  const preferencePending = useIsMutating({ mutationKey: ['ui-preferences-write'] }) > 0
  const commandPending = useIsMutating({ mutationKey: engineCommandKey }) > 0
  const pending = preferencePending || commandPending
  const enabled = preference && connected && !busy && !recordingGuide && !pending
  const scope = JSON.stringify([mid, preference, connected, busy, recordingGuide, pending])
  const gate = useRef(new ManualPoseGate())
  const qc = useQueryClient()
  const lastVisitedRef = useRef<number>(0)
  const [shown, setShown] = useState<{ scope: string; current: ManualPose | null }>({ scope: '', current: null })
  const query = useQuery({ queryKey: ['manual-observation', mid],
    queryFn: ({ signal }) => api.manualObservation(signal), enabled,
    retry: false, staleTime: 0, gcTime: 0, refetchOnMount: 'always',
    refetchInterval: enabled ? MANUAL_POLL_MS : false, refetchIntervalInBackground: true })
  const liveVisited = query.data?.observation.scan_stats?.visited ?? 0
  useEffect(() => {
    if (!scanPref || !enabled) { lastVisitedRef.current = 0; return }
    if (liveVisited > lastVisitedRef.current) {
      lastVisitedRef.current = liveVisited
      void qc.invalidateQueries({ queryKey: ['viewer', mid] })
    }
  }, [liveVisited, scanPref, enabled, mid, qc])
  useEffect(() => { gate.current.reset(scope) }, [scope])
  useEffect(() => {
    const current = enabled && !query.error ? gate.current.receive(query.data, mid, scope) : null
    setShown({ scope, current })
    if (!current) return
    // WS 静默与 REST 缺帧也按源帧本地撤点；重复响应不续期。
    const timeout = setTimeout(() => setShown({ scope, current: null }), Math.max(0, current.expires_at_ms - Date.now()))
    return () => clearTimeout(timeout)
  }, [query.data, query.dataUpdatedAt, query.error, mid, scope, enabled])
  const current = enabled && !query.error && shown.scope === scope && shown.current &&
    shown.current.expires_at_ms > Date.now() ? shown.current : null
  return { current, scanStats: query.data?.observation.scan_stats ?? null, scanTrail: query.data?.observation.scan_trail ?? [], stage: !connected ? '连接已断开，常驻观察暂停' : query.error ? '观察状态读取失败' :
    busy ? '任务期间使用任务自身的位置观察' : query.data?.observation.current &&
      query.data.observation.current.expires_at_ms <= Date.now() ? '坐标已过期，等待新画面' :
      query.data?.observation.stage ?? '正在准备小地图坐标观察' }
}

/** 单选只改变巡航配置；不使用乐观缓存作为回执，也不调用引擎/航线库写接口。 */
export function useSinglePatrolRoute() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ['config-write', 'single-patrol-route'], retry: false,
    mutationFn: async ({ mid, route }: { mid: string; route: Route }) => {
      const guard = () => {
        const draft = useRouteDraft.getState(), ui = useUi.getState(), engine = useEngine.getState()
        if (ui.page !== 'routes' || ui.routeMode !== 'edit' || ui.mapId !== mid || draft.route !== route || draft.dirty ||
            !engine.connected || isTaskActive(engine.snapshot) || engine.snapshot.recording_active || qc.isMutating({ mutationKey: ['config-write'] }) !== 1)
          throw new Error('页面、草稿或任务状态已变化，请重新选择。')
      }
      const item = (s: ConfigSchema) => s.categories?.flatMap(c => c.items).find(i => i.key === '巡航航线')
      const eligible = (s: ConfigSchema) => s.ready && !s.readonly && s.map_id === mid && !s.route_options_error && item(s)?.options.includes(route.id)
      guard()
      const [before, library] = await Promise.all([api.configSchema(), api.routes(mid)])
      guard()
      if (!eligible(before) || library.readonly || JSON.stringify(library.route_store?.routes.find(r => r.id === route.id)) !== JSON.stringify(route))
        throw new Error('当前配置地图或已保存版本与此航线不一致，未修改选择。')
      const response = await api.configSet('巡航航线', [route.id])
      if (!response.ok || response.readonly) throw new Error('巡航选择未写入。')
      await qc.cancelQueries({ queryKey: ['config'] })
      const after = await api.configSchema()
      guard()
      qc.setQueryData(['config'], configQueue(qc).receive(after))
      const selected = item(after)?.value
      if (!eligible(after) || !Array.isArray(selected) || selected.length !== 1 || selected[0] !== route.id)
        throw new Error('读回未确认仅选此航线，请复核巡航选择；未启动。')
    },
    onError: () => { void qc.invalidateQueries({ queryKey: ['config'] }) },
  })
}

export const recordingKey = ['manual-recording'] as const
export function useRecording(poll: boolean) {
  return useQuery({ queryKey: recordingKey, queryFn: ({ signal }) => api.recording(signal), enabled: poll,
    retry: false, refetchOnMount: 'always', refetchInterval: (q) => !poll ? false : q.state.data?.status === 'recording' ? 600 : 3000,
    refetchIntervalInBackground: true })
}
type RecordingCommand = { action: 'start'; mid: string; mode: TakeoffMode } | { action: 'stop' | 'cancel'; session: string }
export function useRecordingCommand() {
  const client = useQueryClient()
  return useMutation({ mutationKey: ['recording-command'],
    mutationFn: (op: RecordingCommand) => op.action === 'start' ? api.recordingStart(op.mid, op.mode) : api.recordingEnd(op.action, op.session),
    onSuccess: async (state) => {
      // 丢弃命令之前发出的轮询，避免旧会话覆盖停止/取消结果。
      await client.cancelQueries({ queryKey: recordingKey })
      client.setQueryData(recordingKey, state)
    },
    onError: () => client.invalidateQueries({ queryKey: recordingKey }),
  })
}
// 临时复核设置随会话保留（切换面板不丢失），不写用户配置。
const useReviewSettings = create<{ session: string | null; strength?: number; raw?: boolean; climb?: string }>(() => ({ session: null }))
export function useRecordingDraft(state: ManualRecording | undefined, mid: string, enabled = true) {
  const saved = useReviewSettings()
  const session = state?.session_id ?? null
  const settings = saved.session === session ? saved : undefined
  const smoothing = settings?.strength ?? defaultSmoothing
  const options = previewOptions(state, mid, smoothing, settings?.strength !== undefined, api.recordingDraft)
  const client = useQueryClient()
  const query = useQuery({ ...options, enabled: enabled && options.enabled })
  return {
    query, result: enabled && options.enabled ? query.data : undefined,
    smoothing, raw: settings?.raw ?? false, climb: settings?.climb ?? '',
    configure: (patch: { strength?: number; raw?: boolean; climb?: string }) =>
      useReviewSettings.setState(previous => ({ ...(previous.session === session ? previous : {}), session, ...patch }), true),
    isCurrent: () => {
      const latest = client.getQueryData<ManualRecording>(recordingKey)
      const review = useReviewSettings.getState()
      return latest?.status === 'stopped' && latest.map_id === mid && latest.session_id === session && latest.seq === state?.seq &&
        (review.session === session ? review.strength ?? defaultSmoothing : defaultSmoothing) === smoothing &&
        client.getQueryData(options.queryKey) === query.data
    },
  }
}

export const useEnvironment = () =>
  useQuery({ queryKey: ['environment'], queryFn: api.environment, retry: false, staleTime: 0 })

export const useResourceSetup = (enabled = true) => useQuery({
  queryKey: ['resource-setup'], queryFn: api.resourceSetup, enabled, retry: false,
  refetchInterval: (query) => !enabled ? false : ['running', 'cancelling'].includes(query.state.data?.status ?? '') ? 1_000 : 10_000,
})
export function useResourceSetupStart() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ['resource-setup-write'],
    mutationFn: (arg: string[] | { packageIds: string[]; source?: string }) =>
      Array.isArray(arg) ? api.resourceSetupStart(arg) : api.resourceSetupStart(arg.packageIds, arg.source),
    onSuccess: (data) => qc.setQueryData(['resource-setup'], data),
  })
}
export function useResourceSetupCancel() {
  const qc = useQueryClient()
  return useMutation({ mutationKey: ['resource-setup-write'], mutationFn: api.resourceSetupCancel,
    onSuccess: (data) => qc.setQueryData(['resource-setup'], data) })
}

export const useLogs = (enabled: boolean) =>
  useQuery({ queryKey: ['logs'], queryFn: api.logs, enabled, refetchInterval: enabled ? 2_000 : false, retry: false })
export const useWindowState = (enabled = true) => useQuery({
  queryKey: ['desktop-window-state'],
  queryFn: api.windowState,
  enabled,
  staleTime: Infinity,
})

/** 窗口命令的返回值即新状态；同步写回查询缓存，让按钮图标和提示立即切换。 */
export const useWindowCommand = () => {
  const queryClient = useQueryClient()
  return useMutation({
    mutationKey: ['desktop-window'],
    mutationFn: api.windowCommand,
    onSuccess: (result) => {
      if (result.ok) queryClient.setQueryData(['desktop-window-state'], { ok: true, maximized: result.maximized })
    },
  })
}

export const useOpenOutput = () => useMutation({ mutationFn: api.openOutput })

/** 用户显式请求重启软件；仅冻结版后端会自动重启，源码模式返回手动重启提示。 */
export function useAppRestart() {
  return useMutation({ mutationKey: ['app-restart'], mutationFn: api.restartApp })
}

export const useMaps = () => useQuery({ queryKey: ['maps'], queryFn: api.maps, staleTime: Infinity })

export function useMapReadiness(mid: string) {
  const maps = useMaps()
  return { ...mapReadiness(mid, maps.data, maps.isPending, maps.error), error: maps.error, retry: maps.refetch }
}

export function useGeometry(mid: string) {
  const context = useMapReadiness(mid)
  const revision = context.map?.revision ?? ''
  return useQuery({
    queryKey: ['geometry', mid, revision],
    queryFn: () => readReadyMap(context, () => api.geometry(mid, revision)),
    staleTime: Infinity,
    enabled: context.ready,
  })
}
export function useTiles(mid: string) {
  const context = useMapReadiness(mid)
  const revision = context.map?.revision ?? ''
  return useQuery({
    queryKey: ['tiles', mid, revision],
    queryFn: () => readReadyMap(context, () => api.tiles(mid, revision)),
    staleTime: Infinity,
    // 几何revision不随后台显示层变化；准备时独立轮询，完成后停止。
    refetchInterval: (query) => query.state.data?.state === 'preparing' ? 500 : false,
    enabled: context.ready,
  })
}

export const useMapManagement = (enabled: boolean) =>
  useQuery({ queryKey: ['map-management'], queryFn: api.mapManagement, enabled })
export const useMapPending = () => useIsMutating({ mutationKey: ['map-management'] }) > 0

function readMapFile(file: File): Promise<MapUploadFile> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(new Error(`无法读取文件：${file.name}`))
    reader.onload = () =>
      resolve({ name: file.webkitRelativePath || file.name, content: String(reader.result).split(',')[1] ?? '' })
    reader.readAsDataURL(file)
  })
}

export function useMapWrite() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ['map-management'],
    gcTime: 0,
    mutationFn: async (
      operation:
        | { action: 'reload' }
        | { action: 'import'; files: File[]; preview: boolean; replace?: boolean; revision?: string },
    ) => {
      if (isTaskActive(useEngine.getState().snapshot) || useEngine.getState().snapshot.recording_active) throw new Error('请停止任务后更新地图')
      if (operation.action === 'reload') return api.mapReload()
      if (
        !operation.files.length ||
        operation.files.length > 16 ||
        operation.files.some((file) => file.size > 64 * 1024 * 1024) ||
        operation.files.reduce((total, file) => total + file.size, 0) > 96 * 1024 * 1024
      )
        throw new Error('每批1～16文件，单文件64MiB、总计96MiB以内')
      const files: MapUploadFile[] = []
      for (const file of operation.files) files.push(await readMapFile(file))
      return api.mapImport(files, operation.preview, operation.replace, operation.revision)
    },
    onMutate: () => useRouteDraft.getState().setSaving(true),
    onSuccess: async (result: MapImportResponse) => {
      if (!result.maps || !result.map_revision) return
      useRouteDraft.getState().clearAll()
      const current = useUi.getState()
      const nextId = result.maps.some((map) => map.id === current.mapId) ? current.mapId : (result.maps[0]?.id ?? '')
      // 已完成丢弃确认；这里发布服务器目录，不能再被“正在保存”的保护挡住切图。
      useUi.setState({
        mapId: nextId,
        runId: nextId === current.mapId ? current.runId : null,
        mapPoint: null,
        mapSearchOpen: false,
        discoverySelection: null,
        hoverRoute: null,
      })
      qc.setQueryData(['maps'], result.maps)
      await Promise.all(
        ['geometry', 'tiles', 'viewer', 'routes', 'config', 'map-management'].map((key) =>
          qc.invalidateQueries({ queryKey: [key] }),
        ),
      )
    },
    onSettled: () => useRouteDraft.getState().setSaving(false),
  })
}

export const useLayerDefs = () => useQuery({ queryKey: ['layers'], queryFn: api.layers, staleTime: Infinity })

export function useOfficialPoints(mid: string, enabled: boolean) {
  return useQuery({
    queryKey: ['official-points', mid],
    queryFn: () => api.officialPoints(mid),
    enabled: Boolean(mid) && enabled,
    staleTime: Infinity,
    retry: false,
  })
}

export function useMacroPlan(mid: string, enabled: boolean) {
  return useQuery({
    queryKey: ['macro-plan', mid],
    queryFn: () => api.macroPlan(mid),
    enabled: Boolean(mid) && enabled,
    staleTime: Infinity,
    retry: false,
  })
}

/** 单独的低频内存流；WS只触发重读，任何一页均有源身份和游标。 */
export function useObservations(mid: string, enabled = true) {
  const qc = useQueryClient()
  const context = useMapReadiness(mid)
  const key = ['observations', mid] as const
  return useQuery({
    queryKey: key, enabled: enabled && context.ready, retry: false, staleTime: 0, gcTime: 30_000,
    refetchOnMount: 'always', refetchIntervalInBackground: false,
    queryFn: ({ signal }) => readObservationWindow(qc.getQueryData<ObservationView>(key),
      (stream, after) => api.observations(mid, stream, after, signal), signal),
    refetchInterval: enabled && context.ready ? OBSERVATION_POLL_MS : false,
  })
}

export function useViewer(mid: string, run: string | null) {
  const active = useEngine((state) => isTaskActive(state.snapshot))
  const persistentScan = useUi((s) => s.persistentScan)
  const refreshCycle = useRefreshCycle()
  const context = useMapReadiness(mid)
  const interval = viewerRefreshInterval(run, active)
  const effectiveInterval = !run && persistentScan && !active ? (interval ? Math.min(interval, 4_000) : 4_000) : interval
  return useQuery({
    queryKey: ['viewer', mid, run, refreshCycle],
    queryFn: () => readReadyMap(context, () => api.viewer(mid, run)),
    enabled: context.ready,
    staleTime: 10_000,
    refetchInterval: context.ready ? effectiveInterval : false,
  })
}

const resultSettleUntil = new WeakMap<QueryClient, number>()

/** 起止/重连先更新轻量结果；停止信号可能早于 finally 写报告，留20秒短轮询收尾窗口。 */
export function refreshLiveData(qc: QueryClient) {
  resultSettleUntil.set(qc, Date.now() + 20_000)
  void qc.invalidateQueries({ queryKey: ['last-result'] })
  void qc.invalidateQueries({ queryKey: ['ui-preferences'] })
  void qc.invalidateQueries({ queryKey: ['observations'] })
  void qc.invalidateQueries({
    predicate: (query) => isLiveViewer(query.queryKey) || ['sightings', 'eggs'].includes(String(query.queryKey[0])),
  })
}

/** 独立轻量投影，不拉 viewer 全量 summary，也不以 lastRun 快照冒充结果。 */
export function useLastPatrolResult(mid: string) {
  const qc = useQueryClient()
  const context = useMapReadiness(mid)
  const active = useEngine((state) => isTaskActive(state.snapshot))
  return useQuery({
    queryKey: ['last-result', mid],
    queryFn: () => readReadyMap(context, () => api.lastResult(mid)),
    enabled: context.ready,
    staleTime: 0,
    retry: false,
    refetchInterval: () => {
      if (!context.ready) return false
      if (Date.now() < (resultSettleUntil.get(qc) ?? 0)) return 750
      return active ? 3_000 : false
    },
  })
}

export const useGates = () =>
  useQuery({ queryKey: ['gates'], queryFn: api.gates, refetchInterval: 5_000, retry: false })

const configQueues = new WeakMap<QueryClient, ConfigWriteQueue>()
function configQueue(qc: QueryClient) {
  let queue = configQueues.get(qc)
  if (!queue) {
    queue = new ConfigWriteQueue(
      () => qc.getQueryData<ConfigSchema>(['config']),
      (schema) => qc.setQueryData(['config'], schema),
      (change) => {
        if (isTaskActive(useEngine.getState().snapshot) || useEngine.getState().snapshot.recording_active)
          return Promise.reject(new Error('任务已启用，请停止后修改配置'))
        return change.kind === 'set' ? api.configSet(change.key, change.value) : api.configReset(change.key)
      },
      () => void qc.invalidateQueries({ queryKey: ['config'] }),
    )
    configQueues.set(qc, queue)
  }
  return queue
}

/** 引擎就绪时丢弃在元数据任务上发出的旧读取；不联动浏览地图。 */
export async function refreshConfigSchema(qc: QueryClient) {
  const filter = { queryKey: ['config'] }
  await qc.cancelQueries(filter)
  await qc.invalidateQueries(filter)
}

/** 元数据在后端后台加载（约 2-4s），未就绪时轮询。 */
export function useConfigSchema() {
  const queue = configQueue(useQueryClient())
  return useQuery({
    queryKey: ['config'],
    queryFn: async ({ signal }) => {
      const schema = await api.configSchema()
      signal.throwIfAborted()
      return queue.receive(schema)
    },
    refetchInterval: (q) => (q.state.data?.ready ? false : 1_000),
  })
}

/** 默认巡航不读模型目录；实验方式或正在浏览实验设置时才读取文件元数据。 */
export function usePerceptionModels(settingsVisible = false) {
  const schema = useConfigSchema()
  const modeItem = schema.data?.categories?.flatMap((category) => category.items)
    .find((item) => item.key === PERCEPTION_MODE_KEY)
  const mode = modeItem ? modeItem.value : PERCEPTION_EXISTING
  const enabled = schema.data?.ready === true && (settingsVisible || mode !== PERCEPTION_EXISTING)
  return useQuery({
    queryKey: ['perception-models'],
    queryFn: api.perceptionModels,
    enabled,
    retry: false,
    staleTime: 0,
    refetchInterval: enabled ? 5_000 : false,
  })
}

/** 按 key 取单个配置项（schema 未就绪时为 undefined） */
export function useConfigItem(key: string): ConfigItem | undefined {
  const schema = useConfigSchema()
  return schema.data?.categories?.flatMap((c) => c.items).find((i) => i.key === key)
}

export const useConfigPending = () => useIsMutating({ mutationKey: ['config-write'] }) > 0

function applyConfigContext(result: ConfigWriteResponse) {
  const mid = result.schema?.map_id
  if (mid && mid !== useUi.getState().mapId) {
    useRouteDraft.getState().clearAll()
    useUi.getState().setMapId(mid)
  }
}

/** 首次起飞一次原子确认，不乐观投影 confirmed，也不在两次写之间启动 refetch。 */
export function useTakeoffConfirm() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ['config-write', 'takeoff-confirm'],
    mutationFn: async ({ mode }: { mode: TakeoffMode }) => {
      if (isTaskActive(useEngine.getState().snapshot)) throw new Error('请停止任务后确认起飞方式')
      if (qc.isMutating({ mutationKey: ['config-write'] }) > 1) throw new Error('正在保存其他配置，请稍后重试')
      await qc.cancelQueries({ queryKey: ['config'] })
      const result = await api.takeoffConfirm(mode)
      const items = result.schema?.categories?.flatMap((category) => category.items) ?? []
      if (!result.ok || result.mode !== mode || result.confirmed !== true || !result.schema?.ready ||
          items.find((item) => item.key === '起飞方式')?.value !== mode ||
          items.find((item) => item.key === '_起飞方式已确认')?.value !== true)
        throw new Error(result.error ?? '后端未确认起飞方式与确认标记')
      // 迟到的读取即使忽略 abort，也不能在 queryFn 结束时让 queue.receive 回灌旧配置。
      await qc.cancelQueries({ queryKey: ['config'] })
      return result
    },
    onSuccess: (result) => qc.setQueryData(['config'], configQueue(qc).receive(result.schema)),
  })
}

export function useConfigSet() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ['config-write'],
    mutationFn: ({ key, value }: { key: string; value: ConfigValue }) => {
      void qc.cancelQueries({ queryKey: ['config'] })
      return configQueue(qc).enqueue({ kind: 'set', key, value })
    },
    onSuccess: (result, change) => {
      applyConfigContext(result)
      if ([PERCEPTION_MODE_KEY, PERCEPTION_MODEL_KEY].includes(change.key))
        void qc.invalidateQueries({ queryKey: ['perception-models'] })
    },
  })
}

export function useConfigReset() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ['config-write'],
    mutationFn: (key?: string) => {
      void qc.cancelQueries({ queryKey: ['config'] })
      return configQueue(qc).enqueue({ kind: 'reset', key })
    },
    onSuccess: (result, key) => {
      applyConfigContext(result)
      if (key === undefined || [PERCEPTION_MODE_KEY, PERCEPTION_MODEL_KEY].includes(key))
        void qc.invalidateQueries({ queryKey: ['perception-models'] })
    },
  })
}

const engineCommandKey = ['engine-command'] as const
const recordedFollowKey = [...engineCommandKey, 'recorded-follow'] as const
const recordedFollowInFlight = new WeakSet<QueryClient>()
export const useRecordedFollowPending = () => useIsMutating({ mutationKey: recordedFollowKey }) > 0
export const useEngineCommand = () => useMutation({ mutationKey: engineCommandKey, mutationFn: (command: EngineCommand) => api.command(command) })

interface RecordedFollowTarget {
  mid: string
  route: Route
  stillSelected: () => boolean
}

/** 确认后才取票；一次预检只允许发出一次启动，失败不重试或回退到原始回放。 */
export function useRecordedFollow() {
  const qc = useQueryClient()
  return useMutation({ mutationKey: recordedFollowKey, retry: false,
    mutationFn: async ({ mid, route, stillSelected }: RecordedFollowTarget) => {
      if (recordedFollowInFlight.has(qc)) throw new Error('有其他任务操作或写入尚未完成，请稍后重试。')
      const read = () => {
        const ui = useUi.getState(), engine = useEngine.getState()
        const maps = qc.getQueryState<MapSummary[]>(['maps'])
        const map = maps?.data?.find(entry => entry.id === mid)
        const library = qc.getQueryState<RouteStoreResponse>(['routes', mid])
        const config = qc.getQueryState<ConfigSchema>(['config'])
        const models = qc.getQueryState<PerceptionModelsResponse>(['perception-models'])
        const health = qc.getQueryState<HealthStatus>(['health'])
        const perception = patrolPerceptionState(config?.data, models)
        const problem = (() => {
          if (ui.page !== 'patrol' || ui.mapId !== mid || !stillSelected()) return '地图、航线或飞行模式已变化，请重新选择。'
          if (!engine.connected || isTaskActive(engine.snapshot) || engine.snapshot.recording_active)
            return '请连接引擎，并先停止巡航或录制。'
          if (health?.status !== 'success' || typeof health.data?.simulate !== 'boolean') return '尚未确认运行模式，不能跟飞。'
          if (health.data.simulate === false && health.data.readonly === true) return '只读模式不能启动录制跟飞。'
          if (maps?.status !== 'success' || !map) return '当前地图目录未就绪。'
          if (library?.status !== 'success' || library.data?.ok !== true || !route.input_track ||
              !library.data.route_store?.routes.includes(route)) return '已保存的录制路线未确认或已更新，请重新选择。'
          if (config?.status !== 'success' || !config.data?.ready) return '任务配置尚未就绪。'
          const selected = config.data.categories?.flatMap(category => category.items).find(item => item.key === '巡航航线')?.value
          const target = selectedRecordedFollowRoute(selected, library.data.route_store.routes)
          if (target.problem || target.route !== route) return target.problem || '所选跟飞航线已变化，请重新选择。'
          if (qc.isMutating({ mutationKey: engineCommandKey, exact: true }) ||
              ['config-write', 'map-management', 'route-write', 'recording-command'].some(key => qc.isMutating({ mutationKey: [key] })) ||
              qc.isMutating({ mutationKey: recordedVerticalKey }))
            return '有其他任务操作或写入尚未完成，请稍后重试。'
          return perception.problem
        })()
        return { problem, config: config?.data, simulate: health?.data?.simulate, expectedPerception: perception.fingerprint,
          focusWait: health?.data?.recorded_follow_focus_wait_s,
          autoFocus: health?.data?.recorded_follow_auto_focus === true,
          identity: JSON.stringify([map, health?.data?.simulate, perception.mode, perception.reference, perception.scheme, perception.fingerprint]) }
      }
      const initial = read()
      if (initial.problem) throw new Error(initial.problem)
      recordedFollowInFlight.add(qc)
      const ctl = new AbortController()
      const observe = () => {
        const next = read()
        if (!ctl.signal.aborted && (next.problem || next.identity !== initial.identity || next.config !== initial.config))
          ctl.abort(new Error(next.problem || '地图或运行条件已变化，请重新预检。'))
      }
      const stop = [useUi.subscribe(observe), useEngine.subscribe(observe),
        qc.getQueryCache().subscribe(event => {
          if (['maps', 'routes', 'config', 'perception-models', 'health', 'gates'].includes(String(event.query.queryKey[0]))) observe()
        }), qc.getMutationCache().subscribe(observe)]
      let phase = '跟飞预检'
      try {
        const title = initial.simulate ? '演示跟飞，不连接游戏' : '按路线跟飞'
        const handoff = !initial.simulate && typeof initial.focusWait === 'number' && initial.focusWait > 0
          ? initial.autoFocus
            ? ` 确认后会尝试自动切回游戏。只有系统拒绝时，才需按提示在 ${initial.focusWait} 秒内手动切回。`
            : ` 确认后，请在工作台提示的 ${initial.focusWait} 秒等待窗口内手动切回游戏。`
          : ''
        const accepted = await confirmAction(`仅本次按已保存的「${route.name || route.id}」${initial.simulate ? '演示跟飞' : '跟飞'}，不会原样回放按键，也不会修改巡航勾选。${handoff}`, {
          title, confirmText: '预检并开始',
        })
        if (!accepted) return false
        observe()
        ctl.signal.throwIfAborted()
        // 从发出预检起保守计时，网络时间也计入，不延长服务端票据寿命。
        const requestedAt = performance.now()
        const receipt = await api.recordedFollowPreflight(mid, route.id, ctl.signal)
        observe()
        ctl.signal.throwIfAborted()
        if (receipt?.ok !== true || receipt.mode !== 'recorded_follow' || receipt.map_id !== mid || receipt.route_id !== route.id ||
            typeof receipt.route_fingerprint !== 'string' || !receipt.route_fingerprint.trim() ||
            typeof receipt.launch_token !== 'string' || !receipt.launch_token.trim() ||
            !Number.isFinite(receipt.expires_in_seconds) || receipt.expires_in_seconds <= 0)
          throw new Error('后端回执与当前路线不符，或缺少有效的启动票据。')
        if (performance.now() - requestedAt >= receipt.expires_in_seconds * 1000)
          throw new Error('启动票据已过期，请重新点击开始。')
        phase = '跟飞启动'
        const result = await api.command({
          action: 'start', mode: 'recorded_follow', map_id: mid, route_id: route.id, launch_token: receipt.launch_token,
          ...(initial.expectedPerception ? { expected_perception: initial.expectedPerception } : {}),
        })
        if (result?.ok !== true) throw new Error('后端未确认启动，请先核对运行状态再重试。')
        return true
      } catch (error) {
        if (phase === '跟飞预检' && ctl.signal.aborted) throw ctl.signal.reason
        if (phase === '跟飞预检' && error instanceof ApiError && [404, 405, 501].includes(error.status))
          throw new Error('无法对这条路线预检：路线已不存在，或当前后端不支持按路线跟飞。请刷新路线库或更新后端。', { cause: error })
        const detail = error instanceof Error ? error.message : '未知错误'
        const issues = error instanceof ApiError ? error.issues.map(issue => issue.message).filter(message => message !== detail) : []
        const hint = phase === '跟飞启动' && !(error instanceof ApiError) ? '。请先核对巡航状态，再决定是否重试。' : ''
        throw new Error(`${phase}未通过：${[detail, ...issues].join('；')}${hint}`, { cause: error })
      } finally {
        stop.forEach(unsubscribe => unsubscribe())
        recordedFollowInFlight.delete(qc)
      }
    },
  })
}

export function useSightings(mid: string) {
  const context = useMapReadiness(mid)
  const active = useEngine((state) => isTaskActive(state.snapshot))
  const persistentScan = useUi((s) => s.persistentScan)
  const refreshCycle = useRefreshCycle()
  return useQuery({
    queryKey: ['sightings', mid, refreshCycle],
    queryFn: () => readReadyMap(context, () => api.sightings(mid)),
    enabled: context.ready,
    refetchInterval: context.ready ? (active ? 3_500 : persistentScan ? 4_000 : 10_000) : false,
  })
}
export function useEggs(mid: string) {
  const context = useMapReadiness(mid)
  const active = useEngine((state) => isTaskActive(state.snapshot))
  const persistentScan = useUi((s) => s.persistentScan)
  return useQuery({
    queryKey: ['eggs', mid],
    queryFn: () => readReadyMap(context, () => api.eggs(mid)),
    enabled: context.ready,
    refetchInterval: context.ready ? (active ? 3_500 : persistentScan ? 4_000 : 10_000) : false,
  })
}
export function useTrialDiscoveries(mid: string, expanded: boolean) {
  const context = useMapReadiness(mid)
  return useQuery({
    queryKey: ['trial-discoveries', mid, context.map?.revision ?? ''],
    queryFn: () => {
      if (!expanded) throw new Error('请先展开试验发现')
      return readReadyMap(context, () => api.trialDiscoveries(mid))
    },
    enabled: expanded && context.ready,
    staleTime: Infinity,
    refetchInterval: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    retry: false,
  })
}

export function useDiscoveryImage(mid: string, runId: string, kind: 'trial' | 'egg' | 'special', sourceId: string | null) {
  const context = useMapReadiness(mid)
  return useQuery({
    queryKey: ['discovery-image', mid, runId, kind, sourceId],
    queryFn: ({ signal }) => {
      if (!sourceId) throw new Error('此来源未保存图片')
      return readReadyMap(context, () => api.discoveryImage(mid, runId, kind, sourceId, signal))
    },
    enabled: context.ready && sourceId !== null,
    staleTime: Infinity,
    gcTime: 0,
    refetchInterval: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    retry: false,
  })
}

export const useHealth = () => useQuery({ queryKey: ['health'], queryFn: api.health, staleTime: Infinity })

export function useReports(mid: string) {
  const context = useMapReadiness(mid)
  return useQuery({
    queryKey: ['reports', mid],
    queryFn: () => readReadyMap(context, () => api.reports(mid)),
    enabled: context.ready,
    staleTime: 0,
  })
}

/** 提交前重新读取状态；断线、缺字段或快照失败均不能当作停止。 */
async function requireListWrite(mid: string) {
  if (useUi.getState().mapId !== mid) throw new Error('地图已切换，请重新确认')
  if (isTaskActive(useEngine.getState().snapshot)) throw new Error('请停止任务后管理列表')
  const snapshot = await api.snapshot()
  if (
    !snapshot ||
    ['enabled', 'running', 'paused'].some(
      (key) => typeof snapshot[key as 'enabled' | 'running' | 'paused'] !== 'boolean',
    ) ||
    isTaskActive(snapshot)
  )
    throw new Error('未确认任务已停止，请停止后重试')
  if (useUi.getState().mapId !== mid) throw new Error('地图已切换，请重新确认')
}

export function useArchiveRuns(mid: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async ({ action, ids }: { action: 'archive' | 'restore'; ids: string[] }) => {
      await requireListWrite(mid)
      const result = await api.archiveRuns(mid, action, ids)
      if (!result.ok || result.readonly) throw new Error(result.error ?? '只读模式：未修改记录列表')
      return result
    },
    onSuccess: async (_result, operation) => {
      // 归档成功后清掉所选报告与旧轨迹缓存；失败则不动选择和证据。
      if (useUi.getState().mapId === mid && operation.action === 'archive') useUi.getState().setRunId(null)
      await qc.cancelQueries({ queryKey: ['viewer', mid] })
      await qc.resetQueries({ queryKey: ['viewer', mid] })
      await qc.invalidateQueries({ queryKey: ['reports', mid] })
    },
  })
}

export function useDismiss(mid: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async ({
      kind,
      refs,
      action,
    }: {
      kind: 'sightings' | 'eggs'
      refs: string[]
      action?: 'dismiss' | 'restore'
    }) => {
      await requireListWrite(mid)
      const result = await api.dismiss(mid, kind, refs, action)
      if (!result.ok || result.readonly) throw new Error(result.error ?? '只读模式：未修改发现列表')
      return result
    },
    onSuccess: (result) => {
      if (result.readonly) return
      for (const key of ['sightings', 'eggs', 'viewer']) void qc.invalidateQueries({ queryKey: [key, mid] })
    },
  })
}

export function useDiscoveryReviews(mid: string) {
  const context = useMapReadiness(mid)
  return useQuery({
    queryKey: ['discovery-reviews', mid],
    queryFn: () => readReadyMap(context, () => api.discoveryReviews(mid)),
    enabled: context.ready,
  })
}

export function useSetDiscoveryReview(mid: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async ({ key, status }: { key: string; status: 'captured' | 'false_positive' | 'active' }) => {
      const result = await api.setDiscoveryReview(mid, key, status)
      if (!result.ok || result.readonly) throw new Error(result.error ?? '只读模式：无法更新归档状态')
      return result
    },
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['discovery-reviews', mid] })
    },
  })
}

export function useRoutes(mid: string) {
  const context = useMapReadiness(mid)
  return useQuery({
    queryKey: ['routes', mid],
    queryFn: () => readReadyMap(context, () => api.routes(mid)),
    enabled: context.ready,
  })
}
export function useRouteWrite(mid: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ['route-write'],
    mutationFn: (
      operation:
        | { action: 'save'; route: Route }
        | { action: 'reset'; rid: string | null }
        | { action: 'activate'; rid: string | null }
        | { action: 'delete'; rid: string },
    ) => {
      if (isTaskActive(useEngine.getState().snapshot) || useEngine.getState().snapshot.recording_active) throw new Error('请停止任务后修改线路库。')
      if (qc.getQueryData<import('./types').HealthStatus>(['health'])?.readonly !== false || qc.getQueryData<import('./types').RouteStoreResponse>(['routes', mid])?.readonly !== false) throw new Error('只读会话不写入线路库。')
      switch (operation.action) {
        case 'save':
          return api.routeSave(mid, operation.route)
        case 'activate':
          return api.routeActivate(mid, operation.rid)
        case 'delete':
          return api.routeDelete(mid, operation.rid)
        case 'reset':
          return api.routeReset(mid, operation.rid)
      }
    },
    onSuccess: (result) => {
      if (result.readonly) return
      qc.setQueryData(['routes', mid], result)
      void qc.invalidateQueries({ queryKey: ['config'] })
      void qc.invalidateQueries({ queryKey: ['viewer', mid] })
    },
  })
}
export function useRouteDraftSource(mid: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (
      operation: { action: 'generate'; scope: 'pending' | 'all' } | { action: 'report'; run: string; route: string },
    ) => {
      if (isTaskActive(useEngine.getState().snapshot)) throw new Error('请停止任务后创建来源草稿')
      const result = await (operation.action === 'generate'
        ? api.routeGenerate(mid, operation.scope)
        : api.routeFromReport(mid, operation.run, operation.route))
      const revision = qc.getQueryData<MapSummary[]>(['maps'])?.find((map) => map.id === mid)?.revision
      if (useUi.getState().mapId !== mid || (revision && result.map_revision !== revision))
        throw new Error('地图目录已变化，请重新扫描并创建草稿')
      return result
    },
  })
}

export function useRouteCheck(mid: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (route: Route) => {
      const result = await api.routeCheck(mid, route)
      const revision = qc.getQueryData<MapSummary[]>(['maps'])?.find((map) => map.id === mid)?.revision
      if (useUi.getState().mapId !== mid || (revision && result.map_revision !== revision))
        throw new Error('地图目录已变化，请重新选择地图再检查。')
      return result
    },
  })
}

export const useRouteImport = (mid: string) =>
  useMutation({ mutationFn: (document: unknown) => api.routeImport(mid, document) })

export const useAppearance = () =>
  useQuery({
    queryKey: ['appearance'],
    queryFn: async () => {
      const result = await api.appearance()
      if (!result.ok) throw new Error(result.error)
      return result
    },
  })
export function useAppearanceSet() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (patch: Partial<AppearanceSettings>) => {
      const result = await api.setAppearance(patch)
      if (!result.ok) throw new Error(result.error)
      return result
    },
    onSuccess: (result) => qc.setQueryData(['appearance'], result),
  })
}
