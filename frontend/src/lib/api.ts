import type {
  HealthStatus,
  SpecialKiboAlarmSettings,
  ManualRecording,
  ObservationDelta,
  RecordingPreview,
  ListWriteResponse,
  ReportIndex,
  LastResultResponse,
  EnvironmentStatus,
  ResourceSetupStatus,
  RouteIssue,
  RouteCheckResponse,
  MapManagement,
  MapImportResponse,
  MapUploadFile,
  ConfigSchema,
  ConfigWriteResponse,
  TakeoffMode,
  TakeoffConfirmResponse,
  AppearanceResponse,
  AppearanceSettings,
  Route,
  RoutePreviewResponse,
  RouteImportResponse,
  RouteStoreResponse,
  DiscoveryData,
  TrialDiscoveries,
  EngineCommand,
  RecordedFollowPreflight,
  RecordedVerticalChange,
  PerceptionModelsResponse,
  GateRow,
  LayerDef,
  MapGeometry,
  MapSummary,
  Snapshot,
  TilesMeta,
  ViewerState,
} from './types'

/* 会话令牌：启动器把它放在 URL ?t= 里。读一次后存 sessionStorage，
   并从地址栏抹掉，避免截图/复制链接时泄露。 */
const TOKEN_KEY = 'kibo.token'
function readToken(): string {
  const url = new URL(window.location.href)
  const fromUrl = url.searchParams.get('t')
  if (fromUrl) {
    sessionStorage.setItem(TOKEN_KEY, fromUrl)
    url.searchParams.delete('t')
    window.history.replaceState(null, '', url.toString())
    return fromUrl
  }
  return sessionStorage.getItem(TOKEN_KEY) ?? ''
}
export const token = readToken()

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public issues: RouteIssue[] = [],
  ) {
    super(message)
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', 'X-Kibo-Token': token, ...init?.headers },
  })
  const body = await res.json().catch(() => {
    throw new ApiError(res.status, '后端响应不是有效的 JSON')
  })
  if (!res.ok || body?.ok === false) {
    const message =
      typeof body?.error === 'string'
        ? body.error
        : typeof body?.detail === 'string'
          ? body.detail
          : res.ok
            ? '操作未成功，请重试'
            : res.status === 422
              ? '请求参数不符合接口格式'
              : res.statusText
    const issues = Array.isArray(body?.issues)
      ? body.issues.filter(
          (issue: unknown): issue is RouteIssue =>
            !!issue &&
            typeof issue === 'object' &&
            typeof (issue as RouteIssue).code === 'string' &&
            typeof (issue as RouteIssue).message === 'string',
        )
      : []
    throw new ApiError(res.status, message, issues)
  }
  return body as T
}
const get = <T>(path: string) => request<T>(path)
const post = <T>(path: string, body?: unknown) => request<T>(path, { method: 'POST', body: JSON.stringify(body ?? {}) })

export const api = {
  environment: () => get<EnvironmentStatus>('/api/environment'),
  resourceSetup: () => get<ResourceSetupStatus>('/api/setup/resources'),
  resourceSetupStart: (packageIds: string[], source?: string) => post<ResourceSetupStatus>('/api/setup/resources/start', source ? { package_ids: packageIds, source } : { package_ids: packageIds }),
  resourceSetupCancel: () => post<ResourceSetupStatus>('/api/setup/resources/cancel'),
  windowState: () => get<{ ok: boolean; maximized: boolean; error?: string }>('/api/native/window'),
  windowCommand: (action: 'minimize' | 'maximize' | 'close' | 'drag') =>
    post<{ ok: boolean; maximized: boolean; error?: string }>(`/api/native/window/${action}`),
  logs: () =>
    get<{ ok: boolean; data: { text: string; note?: string; truncated?: boolean } }>('/api/logs').then(
      (result) => result.data,
    ),
  openOutput: () => post<{ ok: boolean; readonly?: boolean }>('/api/native/open-output'),
  restartApp: () => post<{ ok: boolean; restarting?: boolean; message?: string }>('/api/app/restart'),
  health: () => get<HealthStatus>('/api/health'),
  snapshot: () => get<{ snapshot: Snapshot }>('/api/snapshot').then((r) => r.snapshot),
  command: (command: EngineCommand) => {
    const { action, ...body } = typeof command === 'string' ? { action: command } : command
    return post<{ ok: boolean; snapshot: Snapshot; error?: string }>(`/api/engine/${action}`, body)
  },
  perceptionModels: () => request<PerceptionModelsResponse>('/api/perception/models', { cache: 'no-store' }),
  gates: () => get<{ rows: GateRow[]; readonly?: boolean }>('/api/gates'),

  configSchema: () => request<ConfigSchema>('/api/config/schema', { cache: 'no-store' }),
  configSet: (key: string, value: unknown) => post<ConfigWriteResponse>('/api/config', { key, value }),
  configReset: (key?: string) => post<ConfigWriteResponse>('/api/config/reset', { key: key ?? null }),
  takeoffConfirm: (mode: TakeoffMode) => post<TakeoffConfirmResponse>('/api/config/takeoff/confirm', { mode }),

  layers: () => get<{ layers: LayerDef[]; rainbow: string[] }>('/api/layers'),
  maps: () => get<{ maps: MapSummary[] }>('/api/maps').then((r) => r.maps),
  geometry: (mid: string, revision = '') =>
    get<{ map: MapGeometry }>(`/api/maps/${mid}/geometry?v=${encodeURIComponent(revision)}`).then((r) => r.map),
  tiles: (mid: string, revision = '') => get<TilesMeta>(`/api/maps/${mid}/tiles?v=${encodeURIComponent(revision)}`),
  tileUrl: (mid: string, revision = '') => `/api/maps/${mid}/tiles/{z}/{x}/{y}?v=${encodeURIComponent(revision)}`,
  imageUrl: (mid: string, w = 2048, revision = '') => `/api/maps/${mid}/image?w=${w}&v=${encodeURIComponent(revision)}`,
  imageRegionUrl: (mid: string, w: number, region: number[], revision = '') =>
    `/api/maps/${encodeURIComponent(mid)}/image?w=${w}&x0=${region[0]}&y0=${region[1]}&x1=${region[2]}&y1=${region[3]}&v=${encodeURIComponent(revision)}`,
  mapManagement: () => get<MapManagement>('/api/maps/manage'),
  mapReload: () => post<MapImportResponse>('/api/maps/reload'),
  mapImport: (files: MapUploadFile[], preview: boolean, replace = false, revision?: string) =>
    post<MapImportResponse>('/api/maps/import', { files, preview, replace, revision }),
  observations: (mid: string, stream: string | null, after: number, signal: AbortSignal) =>
    request<{ delta: ObservationDelta }>(`/api/maps/${encodeURIComponent(mid)}/observations?after=${after}${stream ? `&stream=${encodeURIComponent(stream)}` : ''}`,
      { signal, cache: 'no-store' }).then(r => r.delta),
  viewer: (mid: string, run?: string | null) =>
    get<{ state: ViewerState }>(`/api/maps/${mid}/viewer${run ? `?run=${encodeURIComponent(run)}` : ''}`).then(
      (r) => r.state,
    ),
  sightings: (mid: string) => get<{ data: DiscoveryData }>(`/api/maps/${mid}/sightings`).then((r) => r.data),
  officialPoints: (mid: string) =>
    get<{
      data: {
        map_id: string
        layers: Record<string, [number, number, string, number | null][]>
        catalog?: Record<string, { name: string; count: number; icon_key: string | null }[]>
        icon_map?: Record<string, string>
      }
    }>(`/api/maps/${encodeURIComponent(mid)}/official-points`).then((r) => r.data),
  macroPlan: (mid: string) =>
    get<{
      data: {
        map_id: string
        routes: {
          id: string
          name: string
          tp_name: string
          tp_landing_xy: [number, number]
          tp_alt_m?: number
          is_highland?: boolean
          distance_m: number
          climb_m?: number
          drop_m?: number
          est_seconds: number
          waypoints: { x: number; y: number; z?: number }[]
          kibos_covered: number
          eggs_covered: number
        }[]
      }
    }>(`/api/maps/${encodeURIComponent(mid)}/macro-plan`).then((r) => r.data),
  trialDiscoveries: (mid: string) =>
    request<{ data: TrialDiscoveries }>(`/api/maps/${encodeURIComponent(mid)}/trial-discoveries`, { cache: 'no-store' })
      .then((result) => result.data),
  discoveryImage: async (mid: string, runId: string, kind: 'trial' | 'egg' | 'special', sourceId: string, signal?: AbortSignal) => {
    const path = `/api/maps/${encodeURIComponent(mid)}/discovery-images/${encodeURIComponent(runId)}/${kind}/${encodeURIComponent(sourceId)}`
    const response = await fetch(path, { headers: { 'X-Kibo-Token': token }, cache: 'no-store', signal })
    if (!response.ok) throw new ApiError(response.status, '此来源图片缺失、已变化或不可读取')
    const blob = await response.blob()
    if (!['image/png', 'image/jpeg'].includes(blob.type) || blob.size === 0 || blob.size > 8 * 1024 * 1024)
      throw new ApiError(response.status, '证据图片格式或大小不符')
    return blob
  },
  mapIcon: async (key: string) => {
    const response = await fetch(`/api/map-icons/${encodeURIComponent(key)}`, {
      headers: { 'X-Kibo-Token': token }, cache: 'no-store',
    })
    if (!response.ok) throw new ApiError(response.status, '本地图标不可用')
    const blob = await response.blob()
    if (!['image/png', 'image/webp'].includes(blob.type) || !blob.size || blob.size > 1024 * 1024)
      throw new ApiError(response.status, '图标格式或大小不符')
    return blob
  },
  eggs: (mid: string) => get<{ data: DiscoveryData }>(`/api/maps/${mid}/eggs`).then((r) => r.data),

  recording: (signal: AbortSignal) => request<{ ok: true; recording: ManualRecording }>('/api/recording', { signal, cache: 'no-store' }).then(r => r.recording),
  recordingStart: (map_id: string, takeoff_mode: TakeoffMode) =>
    post<{ ok: true; recording: ManualRecording }>('/api/recording/start', { map_id, takeoff_mode }).then(r => r.recording),
  recordingEnd: (action: 'stop' | 'cancel', session_id: string) =>
    post<{ ok: true; recording: ManualRecording }>(`/api/recording/${action}`, { session_id }).then(r => r.recording),
  savedShape: (route: Route, low:number, high:number, wanted:number, tolerance:number, signal?:AbortSignal) =>
    request<import('./types').SavedShapePreview>('/api/recording/saved-shape', { method:'POST', body:JSON.stringify({route,low,high,wanted,tolerance}), signal }),
  recordedEditPreview: (mid: string, route: Route, candidate: Route, signal?: AbortSignal) =>
    request<import('./types').RecordedEditPreview>(`/api/maps/${encodeURIComponent(mid)}/routes/recorded-edit-preview`, {
      method: 'POST', body: JSON.stringify({ route, candidate }), signal, cache: 'no-store',
    }),
  recordedVerticalPreview: (mid: string, route: Route, change: RecordedVerticalChange, signal: AbortSignal) =>
    request<{ ok: true; route: Route }>(`/api/maps/${encodeURIComponent(mid)}/routes/recorded-vertical-preview`, {
      method: 'POST', body: JSON.stringify({ route, ...change }), signal, cache: 'no-store',
    }),
  manualObservation: (signal: AbortSignal) =>
    request<import('./types').ManualObservationResponse>('/api/manual-observation', { signal, cache: 'no-store' }),
  specialKiboAlarm: () => request<SpecialKiboAlarmSettings>('/api/special-kibo-alarm', { cache: 'no-store' }),
  setSpecialKiboAlarm: (enabled: boolean) => post<SpecialKiboAlarmSettings>('/api/special-kibo-alarm', { enabled }),
  setSpecialKiboAlarmSound: async (file: File) => {
    if (file.size > 5 * 1024 * 1024) throw new Error('请选择不超过 5 MB 的 MP3 文件。')
    return request<SpecialKiboAlarmSettings>('/api/special-kibo-alarm/sound', {
      method: 'POST', body: file, headers: { 'Content-Type': 'audio/mpeg', 'X-Alarm-Filename': encodeURIComponent(file.name) },
    })
  },
  resetSpecialKiboAlarmSound: () => request<SpecialKiboAlarmSettings>('/api/special-kibo-alarm/sound', { method: 'DELETE' }),
  testSpecialKiboAlarmSound: () => post<{ ok: true }>('/api/special-kibo-alarm/test', {}),
  uiPreferences: () => request<import('./types').UiPreferencesResponse>('/api/ui-preferences', { cache: 'no-store' }),
  setUiPreferences: (patch: Partial<Pick<import('./types').UiPreferences, 'last_map_id' | 'persistent_coordinates' | 'persistent_scan' | 'persistent_auto_refresh' | 'persistent_coverage'>>) =>
    post<import('./types').UiPreferencesResponse>('/api/ui-preferences', patch),
  recordingDraft: (session_id: string, smoothing: number, signal?: AbortSignal) =>
    request<RecordingPreview>('/api/recording/draft', { method: 'POST', body: JSON.stringify({ session_id, smoothing }), signal }),
  recordingSaveMacro: (session_id: string, mode: 'macro' | 'both', smoothing: number) =>
    post<{ ok: true; map_id: string; mode: 'macro' | 'both'; saved_ids: string[]; saved_names: string[]; stats?: Record<string, number> }>(
      '/api/recording/save-macro', { session_id, mode, smoothing }),
  routes: (mid: string) => get<RouteStoreResponse>(`/api/maps/${mid}/routes`),
  routeSave: (mid: string, route: Route, activate = false) =>
    post<RouteStoreResponse>(`/api/maps/${mid}/routes`, { route, activate }),
  routeActivate: (mid: string, rid: string | null) =>
    rid === null
      ? post<RouteStoreResponse>(`/api/maps/${mid}/routes/active`, { route_id: null })
      : post<RouteStoreResponse>(`/api/maps/${mid}/routes/${encodeURIComponent(rid)}/activate`),
  routeReset: (mid: string, route_id: string | null) =>
    post<RouteStoreResponse>(`/api/maps/${mid}/routes/reset`, { route_id }),
  routeDelete: (mid: string, rid: string) =>
    request<RouteStoreResponse>(`/api/maps/${mid}/routes/${encodeURIComponent(rid)}`, { method: 'DELETE' }),
  routeGenerate: (mid: string, scope: 'pending' | 'all') =>
    post<RoutePreviewResponse>(`/api/maps/${mid}/routes/generate`, { scope }),
  routeFromReport: (mid: string, run_id: string, route_id: string) =>
    post<RoutePreviewResponse>(`/api/maps/${mid}/routes/from-report`, { run_id, route_id }),
  recordedFollowPreflight: (mid: string, route_id: string, signal: AbortSignal) =>
    request<RecordedFollowPreflight>(`/api/maps/${encodeURIComponent(mid)}/routes/recorded-follow-preflight`, {
      method: 'POST', body: JSON.stringify({ route_id, use_patrol_selection: true }), signal, cache: 'no-store',
    }),
  playbackCheck: (mid: string, route: Route, signal: AbortSignal) =>
    request<import('./types').PlaybackCheck>(`/api/maps/${encodeURIComponent(mid)}/routes/playback-check`, { method: 'POST', body: JSON.stringify({ route }), signal, cache: 'no-store' }),
  routeCheck: (mid: string, route: Route) => post<RouteCheckResponse>(`/api/maps/${mid}/routes/validate`, { route }),
  confirmGroundSpace: (mid: string, route: Route) =>
    post<{ ok: true; digest: string }>(`/api/maps/${mid}/routes/confirm-ground-space`, { route }),
  routeImport: (mid: string, document: unknown) =>
    post<RouteImportResponse>(`/api/maps/${mid}/routes/import`, document),

  lastResult: (mid: string) => get<LastResultResponse>(`/api/maps/${mid}/last-result`),
  reports: (mid: string) => get<ReportIndex>(`/api/maps/${mid}/reports`),
  archiveRuns: (mid: string, action: 'archive' | 'restore', ids: string[]) =>
    post<ListWriteResponse>(`/api/maps/${mid}/reports/archive`, { action, ids }),

  dismiss: (mid: string, kind: 'sightings' | 'eggs', refs: string[], action: 'dismiss' | 'restore' = 'dismiss') =>
    post<ListWriteResponse>(`/api/maps/${mid}/dismiss`, {
      kind,
      action,
      refs,
    }),

  discoveryReviews: (mid: string) =>
    get<{ ok: boolean; map_id: string; reviews: Record<string, { status: 'captured' | 'false_positive'; updated_at: number }> }>(
      `/api/maps/${mid}/discovery-reviews`,
    ),
  setDiscoveryReview: (mid: string, key: string, status: 'captured' | 'false_positive' | 'active') =>
    post<{ ok: boolean; readonly?: boolean; error?: string; reviews?: Record<string, { status: 'captured' | 'false_positive'; updated_at: number }> }>(
      `/api/maps/${mid}/discovery-reviews`,
      { key, status },
    ),

  appearance: () => get<AppearanceResponse>('/api/appearance'),
  setAppearance: (patch: Partial<AppearanceSettings>) => post<AppearanceResponse>('/api/appearance', patch),

  gathering: (mapId?: string) =>
    get<import('./types').GatheringResponse>(mapId ? `/api/gathering?map_id=${encodeURIComponent(mapId)}` : '/api/gathering'),
  setGatheringConfig: (patch: Partial<import('./types').GatherConfig>) =>
    post<{ ok: true; config: import('./types').GatherConfig }>('/api/gathering/config', patch),
  clearGatheringRecords: () =>
    request<{ ok: true; summary: import('./types').GatherSummary }>('/api/gathering/records', { method: 'DELETE' }),

  updatesCheck: () =>
    request<import('./types').GithubUpdateCheckResponse>('/api/updates/check', { cache: 'no-store' }),
  updatesDownloadStart: (url: string, file_name?: string) =>
    post<import('./types').GithubUpdateDownloadStatus>('/api/updates/download', { url, file_name: file_name ?? '' }),
  updatesDownloadStatus: () =>
    request<import('./types').GithubUpdateDownloadStatus>('/api/updates/download/status', { cache: 'no-store' }),
  updatesDownloadCancel: () =>
    post<import('./types').GithubUpdateDownloadStatus>('/api/updates/download/cancel'),
  updatesApply: () =>
    post<{ ok: true; restarting: boolean; message: string }>('/api/updates/apply'),

  exportDiagnostics: (body?: { run_id?: string | null; run_ids?: string[] | null; open_folder?: boolean }) =>
    post<{
      ok: true
      run_id: string | null
      run_ids?: string[]
      run_count?: number
      filename: string
      size_bytes: number
      file_count: number
      skipped_count: number
      truncated: boolean
      opened_folder: boolean
      download_url: string
    }>('/api/runs/export', {
      run_id: body?.run_id ?? null,
      ...(body?.run_ids && body.run_ids.length > 0 ? { run_ids: body.run_ids } : {}),
      open_folder: body?.open_folder ?? true,
    }),

  exportDiscoveryEvidence: (body: { map_id: string; items: Record<string, unknown>[]; run_ids: string[] }) =>
    post<{
      ok: true
      filename: string
      size_bytes: number
      file_count: number
      item_count: number
      run_count: number
      truncated: boolean
      download_url: string
    }>('/api/discoveries/evidence-export', body),

  downloadExportBlob: async (filename: string) => {
    const res = await fetch(`/api/runs/export/${encodeURIComponent(filename)}`, {
      headers: { 'X-Kibo-Token': token },
      cache: 'no-store',
    })
    if (!res.ok) throw new ApiError(res.status, '下载导出包失败')
    return res.blob()
  },
}

export function wsUrl() {
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}/api/ws?t=${encodeURIComponent(token)}`
}
