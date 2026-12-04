import { actionDescription, altitudeAction, isRecordedRoute } from '@/lib/route-departure'
import { computeSmoothAltitudeEndPoints } from './elevation-utils'
import { moveRecordedPoint } from '@/lib/recorded-edit'
import { api } from '@/lib/api'
import { isTaskActive } from '@/lib/patrol-state'
import { recordedMarkers, routePaths } from '@/lib/route-geometry'
import L from 'leaflet'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  useConfigSchema,
  useDiscoveryReviews,
  useEggs,
  useGeometry,
  useLayerDefs,
  useMaps,
  useManualObservation,
  useMacroPlan,
  useObservations,
  useOfficialPoints,
  useRoutes,
  useRecordedEdit,
  useSightings,
  useTiles,
  useViewer,
} from '@/lib/queries'
import type { MapGeometry, MapPointDetails, PlannedWaypoint, TilesMeta, WorldPoint } from '@/lib/types'
import { useUi } from '@/stores/ui'
import { useRouteDraft } from '@/stores/routeDraft'
import { useTrackPreview } from '@/stores/trackPreview'
import { useEngine } from '@/stores/engine'
import {
  activePatrolPaths,
  activePatrolPlan,
  currentPatrolObservations,
  samePatrol,
  headingRotation,
  isFresh,
  located,
  plannedRouteIds,
  playerPose,
  trajectoryShape,
  routeLegs,
  nearestRouteSegment,
  tpDiagnostics,
  motionDiagnostics,
} from './data'
import { fitWorldToHeight, mapController } from './controller'
import { makeWorldCrs, toLatLng, worldBounds } from './crs'
import { CoverageLayer } from './CoverageLayer'
import { LifecycleCanvas } from './LifecycleCanvas'
import { CoordinateGuideLayer } from './CoordinateGuideLayer'
import { RecordingOverlay } from './RecordingOverlay'
import { NameLabelLayer } from './NameLabelLayer'
import { DisplayTiles, type BaseImageState } from './DisplayTiles'
import { landmarkSymbol, bindLandmarkKeys } from './landmarks'
import { displaySpawns, habitatForSpawn, selectedPortrait, speciesForDiscovery } from './habitat-species'
import { portraitSource } from './portraits'
import type { CoverageSpec } from './coverage-mask'
import { useRefreshCycle } from '@/lib/useRefreshCycle'

/* 2D 全景视口。Leaflet 以命令式方式管理，React 只负责把数据灌进各图层。
 * 渲染器统一用 Canvas（preferCanvas），上千个点位也能保持流畅拖拽缩放。
 * 所有图层均由独立 LayerGroup 管理，开关不重建地图。 */

// 所有图层共用安全文本与编辑命中规则，避免静态目录闭包依赖每次任务刷新。
const tooltip = (text: string) => {
  const element = document.createElement('span')
  element.textContent = text
  return element
}
// 标签不扩展可拖动/点击范围，也不遮住相邻航点的鼠标事件；每个独立动作各自渲染为一个白底黑字无边框大圆角胶囊。
const addAltitudeBadges = (
  marker: HTMLElement,
  action: ReturnType<typeof altitudeAction>,
  explicitActions?: readonly { kind: string; seconds?: number; mode?: 'smooth' | 'stop' }[],
  extras?: { takeoff?: boolean; landSeconds?: number | null; gatherLabel?: string; sprint?: boolean },
) => {
  const pills: string[] = []
  if (explicitActions?.length) {
    for (const item of explicitActions) {
      pills.push(actionDescription(item as Parameters<typeof actionDescription>[0]))
    }
  } else {
    if (extras?.takeoff) pills.push('起飞')
    if (action) pills.push(action.tagLabel)
    if (extras?.landSeconds !== undefined && extras.landSeconds !== null) {
      pills.push(extras.landSeconds > 0 ? `落地 ${extras.landSeconds}秒` : '落地')
    }
  }
  if (extras?.gatherLabel) pills.push(extras.gatherLabel)
  if (extras?.sprint) pills.push('Shift冲刺')
  if (!pills.length) return
  const badges = document.createElement('span')
  badges.className = 'pointer-events-none absolute left-full top-1/2 ml-1 flex -translate-y-1/2 gap-1 whitespace-nowrap'
  badges.setAttribute('aria-hidden', 'true') // 地图按钮与提示均另有完整文字描述。
  for (const text of pills) {
    const badge = tooltip(text)
    badge.className = 'rounded-full bg-white px-2 py-0.5 text-[10px] font-medium leading-tight text-neutral-900 shadow-sm'
    badges.append(badge)
  }
  marker.classList.add('relative')
  marker.append(badges)
}

/** 边飞边调的理论结束点：巡航用同色小实点，线路编辑保留白点绿边。 */
const addSmoothEndMarkers = (
  target: L.LayerGroup,
  route: { waypoints?: PlannedWaypoint[]; actions_version?: 1; name?: string },
  patrolColor?: string,
) => {
  const wps = route.waypoints
  if (!wps || wps.length < 2) return
  const endpoints = computeSmoothAltitudeEndPoints({
    waypoints: wps as Parameters<typeof computeSmoothAltitudeEndPoints>[0]['waypoints'],
    actions_version: route.actions_version,
  })
  for (const ep of endpoints) {
    const dirName = ep.direction === 'ascend' ? '上升' : '下降'
    const dzVal = Math.round(ep.deltaM)
    const dzText = `${dzVal >= 0 ? '+' : ''}${dzVal}m`
    const tip = `${dirName}结束 水平${Math.round(ep.distanceM)}m 高度 ${dzText}`
    if (patrolColor !== undefined) {
      L.circleMarker(toLatLng(ep.x, ep.y), { radius: 2.5, stroke: false, fillColor: patrolColor, fillOpacity: .95 })
        .bindTooltip(tooltip(tip))
        .addTo(target)
      continue
    }
    const dot = document.createElement('span')
    dot.className = 'block size-2.5 rounded-full border-2 border-emerald-500 bg-white shadow-sm'
    L.marker(toLatLng(ep.x, ep.y), {
      zIndexOffset: -40,
      icon: L.divIcon({ html: dot, className: '', iconSize: [10, 10], iconAnchor: [5, 5] }),
    })
      .bindTooltip(tooltip(tip))
      .addTo(target)
  }
}
const consumedMapEvents = new WeakSet<Event>()
const consumeMapEvent = (event: L.LeafletMouseEvent) => {
  if (event.originalEvent) { consumedMapEvents.add(event.originalEvent); L.DomEvent.stopPropagation(event.originalEvent) }
}
const inspectPoint = (point: MapPointDetails) => {
  useUi.getState().selectMapPoint(point)
}

export function MapView() {
  const mapId = useUi((s) => s.mapId)
  const preferencesReady = useUi(s => s.preferencesReady)
  const maps = useMaps()
  const tiles = useTiles(mapId)
  const geometry = useGeometry(mapId)
  const setMapId = useUi((s) => s.setMapId)
  useEffect(() => {
    if (preferencesReady && maps.isSuccess && maps.data?.length && !maps.data.some((m) => m.id === mapId)) setMapId(maps.data[0].id)
  }, [maps.data, maps.isSuccess, mapId, setMapId, preferencesReady])
  if (maps.error)
    return (
      <div role="alert" className="grid h-full place-items-center p-8 text-sm">
        <div className="max-w-md text-center">
          <p className="text-destructive">地图列表读取失败：{maps.error.message}</p>
          <Button variant="outline" size="sm" className="mt-3" onClick={() => void maps.refetch()}>
            重试地图列表
          </Button>
        </div>
      </div>
    )
  if (maps.data?.length === 0)
    return (
      <div className="grid h-full place-items-center p-10 text-center text-sm text-muted-foreground">
        <div>
          <p className="mb-3 font-medium text-foreground">尚未导入地图</p>
          <p>首次使用请先下载至少一张地图，完成后重启软件。</p>
          <p className="mt-2 text-xs">通用模板、图标和 OCR 已随包提供，无需另行下载。</p>
          <Button variant="outline" className="mt-4" onClick={async () => {
            await useUi.getState().setPage('settings')
            if (useUi.getState().page === 'settings') useUi.getState().setSettingsSection('resources')
          }}>下载地图</Button>
          <p className="mt-3 text-xs">已有本地地图也可通过左上角“地图”管理入口导入。</p>
        </div>
      </div>
    )
  if (geometry.error && !geometry.data)
    return (
      <div role="alert" className="grid h-full place-items-center p-8 text-sm text-destructive">
        地图加载失败：{geometry.error.message}。可在地图管理中重新扫描。
      </div>
    )
  if (!geometry.data) {
    return <div className="grid h-full place-items-center text-sm text-muted-foreground">加载地图…</div>
  }
  // 只在地图/几何变化时重建视口；底图元数据独立就绪，不能挡住几何。
  const { world_size: [width, height] } = geometry.data
  return <LeafletMap key={`${mapId}:${geometry.data.revision ?? ''}:${width}:${height}`}
    tiles={tiles.data} tilesError={Boolean(tiles.error)} geometry={geometry.data} />
}

// flyTo 的逐帧动画不受 zoomAnimation 控制；本地图的聚焦/适配统一走即时变换。
class WorldMap extends L.Map {
  flyTo(center: L.LatLngExpression, zoom?: number, options?: L.ZoomPanOptions): this {
    return this.setView(center, zoom, { ...options, animate: false })
  }
}

function LeafletMap({ tiles, tilesError, geometry }: { tiles?: TilesMeta; tilesError: boolean; geometry: MapGeometry }) {
  const el = useRef<HTMLDivElement>(null)
  const mapRef = useRef<L.Map | null>(null)
  const coverageRef = useRef<CoverageLayer | null>(null)
  const trajectoryLayers = useRef<{ layer: L.Polyline | L.CircleMarker; kind: string; points: WorldPoint[]; color: string }[]>([])
  const pulseDotLayers = useRef<L.CircleMarker[]>([])
  const guideRef = useRef<CoordinateGuideLayer | null>(null)
  const groups = useRef<Record<string, L.LayerGroup>>({})
  const followZoomSet = useRef(false)
  const followedRun = useRef<number | null>(null)
  const playerRef = useRef<L.Marker | null>(null)
  const playerIcon = useRef<{ element: HTMLSpanElement; dot: boolean; heading: number | null; confirmed: boolean } | null>(null)
  const followPan = useRef<{ at: number; target: L.LatLng } | null>(null)
  const [W, H] = geometry.world_size
  const tile = 512
  const displayRef = useRef<DisplayTiles | null>(null)
  const [baseState, setBaseState] = useState<BaseImageState>('loading')
  const [viewportReady, setViewportReady] = useState(false)

  // ── 创建 / 销毁 ──
  useEffect(() => {
    if (!el.current) return
    const bounds = worldBounds(W, H)
    const map = new WorldMap(el.current, {
      crs: makeWorldCrs(W, H, tile),
      preferCanvas: true,
      renderer: new LifecycleCanvas(),
      zoomControl: false,
      attributionControl: false,
      zoomAnimation: false,
      markerZoomAnimation: false,
      zoomSnap: 0,
      zoomDelta: 0.5,
      wheelPxPerZoomLevel: 90,
      minZoom: -1,
      maxZoom: 6,
      maxBounds: bounds.pad(0.25),
      maxBoundsViscosity: 0.8,
    })
    const basePane = map.createPane('baseImagePane')
    basePane.classList.add('leaflet-base-image-pane')
    basePane.style.zIndex = '210'
    basePane.style.pointerEvents = 'none'
    const trajectoryPane = map.createPane('trajectoryPane')
    trajectoryPane.style.zIndex = '460'
    trajectoryPane.style.pointerEvents = 'none'
    const spawnsPane = map.createPane('spawnsPane')
    spawnsPane.style.zIndex = '520'
    const discoveriesPane = map.createPane('discoveriesPane')
    // 不在此 pane 建立堆叠上下文，使发现图标按各自 z-index 与 tooltipPane(650) 交错：
    // 非焦点图标(635/640) < 悬停弹窗(650) < 焦点图标(680)
    discoveriesPane.style.zIndex = 'auto'
    setBaseState('loading')
    displayRef.current = new DisplayTiles(map, geometry.id, bounds, setBaseState)
    guideRef.current = new CoordinateGuideLayer([W, H]).addTo(map)
    coverageRef.current = new CoverageLayer().addTo(map)
    for (const key of [
      'diagnostics',
      'bounds',
      'target',
      'planned',
      'coverage',
      'otherRoutes',
      'estCoverage',
      'estimated',
      'trajectoryRaw',
      'spawns',
      'visited',
      'tp',
      'names',
      'sightings',
      'eggs',
      'weakSignals',
      'eggCatalog',
      'macroPlan',
      'officialEggs',
      'visitedEggs',
      'colTrees',
      'colBuild',
      'colFlower',
      'colHerb',
      'colFood',
      'colBerry',
      'colOther',
      'colChest',
      'colDailyChest',
      'colCollection',
      'colPuzzle',
      'colChallenge',
      'player',
      'edit',
      'routeIssues',
    ])
      groups.current[key] = (key === 'names' ? new NameLabelLayer([]) : L.layerGroup()).addTo(map)
    map.setView([0, 0], 0) // 先给个视图，真正的 fitBounds 等容器有尺寸后再做
    mapRef.current = map

    map.on('mousemove', (e: L.LeafletMouseEvent) => mapController.emitCursor({ x: e.latlng.lng, y: e.latlng.lat }))
    map.on('mouseout', () => mapController.emitCursor(null))
    // 用户手动拖动地图 = 想自己看别处 → 自动关闭"跟随玩家"。
    // dragstart 只由指针拖动触发，跟随用的 setView/panTo 不会触发。
    map.on('dragstart', () => {
      const ui = useUi.getState()
      if (ui.followPlayer) ui.setFollowPlayer(false)
    })

    // 容器尺寸变化（导航切换、面板开合）时重新量尺寸；首次拿到非零尺寸时适配全图
    let fitted = false
    const fitIfSized = () => {
      map.invalidateSize({ pan: false })
      const size = map.getSize()
      if (fitted || size.x <= 0 || size.y <= 0) return
      fitted = true
      fitWorldToHeight(map, bounds, false)
      mapController.attach(map, bounds)
      setViewportReady(true)
    }
    const ro = new ResizeObserver(fitIfSized)
    ro.observe(el.current)
    fitIfSized()
    return () => {
      ro.disconnect()
      displayRef.current?.remove()
      displayRef.current = null
      mapController.detach(map)
      map.remove()
      mapRef.current = null
      playerRef.current = null
      playerIcon.current = null
      followPan.current = null
      coverageRef.current = null
      trajectoryLayers.current = []
      pulseDotLayers.current = []
      guideRef.current = null
      groups.current = {}
    }
  }, [geometry.id, geometry.revision, W, H, tile])

  useEffect(() => {
    if (viewportReady && tiles) displayRef.current?.update(tiles)
  }, [tiles, viewportReady])

  const refreshCycle = useRefreshCycle()
  const onPatrolPage = useUi((s) => s.page === 'patrol')
  const historic = useUi((s) => s.page === 'history')
  const editing = useUi(s => s.page === 'routes' && !s.recordingGuide)
  const recording = useUi(s => s.page === 'routes' && s.recordingGuide)
  const derivedEdit = useRecordedEdit(geometry.id)
  const deriveRequest = useRef(derivedEdit.mutateAsync)
  deriveRequest.current = derivedEdit.mutateAsync
  const [editError, setEditError] = useState('')
  const taskLocked = useEngine(s => isTaskActive(s.snapshot) || s.snapshot.recording_active === true)
  const draftRoute = useRouteDraft((s) => s.route)
  const draftPaths = useMemo(() => draftRoute && routePaths(draftRoute), [draftRoute])
  const trackPreview = useTrackPreview(s => s.preview)
  const draftDirty = useRouteDraft(s => s.dirty)
  const selectedWaypoint = useRouteDraft((s) => s.selected)
  const validation = useRouteDraft((s) => s.validation)
  const mapEditing = useRouteDraft((s) => s.mapEditing)
  const routeSaving = useRouteDraft((s) => s.saving) || derivedEdit.isPending || taskLocked
  const layers = useUi((s) => s.layers)
  const persistentScan = useUi((s) => s.persistentScan)
  const persistentCoverage = useUi((s) => s.persistentCoverage)
  const initLayers = useUi((s) => s.initLayers)
  const defs = useLayerDefs()
  useEffect(() => {
    if (defs.data) initLayers(Object.fromEntries(defs.data.layers.map((l) => [l.key, l.default])))
  }, [defs.data, initLayers])
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    coverageRef.current?.setVisibility({ ...layers, persistentCoverage: persistentScan && persistentCoverage !== 'off' })
    for (const [key, group] of Object.entries(groups.current)) {
      const layerKey = key === 'eggCatalog' ? 'eggs' : key
      if ((layers[layerKey] ?? layerKey !== 'diagnostics') === false && !(key === 'planned' && editing)) group.remove()
      else if (!map.hasLayer(group)) group.addTo(map)
    }
  }, [layers, persistentScan, persistentCoverage, editing])
  const runId = useUi((s) => s.runId)
  const hoverRoute = useUi((s) => s.hoverRoute)
  const viewer = useViewer(geometry.id, historic ? runId : null)
  const manualObservation = useManualObservation(geometry.id)
  const observations = useObservations(geometry.id, !historic && !editing && !recording)
  const snapshot = useEngine((s) => s.snapshot)
  const active = isTaskActive(snapshot) || snapshot.phase === '正在停止…'
  const activePlan = activePatrolPlan(snapshot, geometry.id)
  const observationView = observations.data?.stream_id && observations.data.map_id === geometry.id ? observations.data : null
  const liveTrajectory = useMemo(() => historic ? null : active
    ? currentPatrolObservations(observationView, activePlan) : observationView,
  [historic, active, observationView, activePlan])
  // 同一run从内存切归档时保留已提交线，等归档返回再替换，不能先清空一帧。
  const historyFallback = historic && runId === observationView?.run_id ? observationView : null
  // 启动/换线等身份空窗，不把上一轮落盘轨迹或查询缓存当成本轮轨迹。
  const trajectory = useMemo(() => historic ? viewer.data?.trajectory ?? historyFallback?.points ?? []
    : liveTrajectory?.points ?? (active ? [] : viewer.data?.trajectory ?? []),
  [historic, viewer.data?.trajectory, historyFallback?.points, liveTrajectory?.points, active])
  const sweep = historic ? viewer.data?.trajectory_sweep ?? historyFallback?.sweep
    : liveTrajectory?.sweep ?? (active || liveTrajectory ? null : viewer.data?.trajectory_sweep)
  const trajectoryPaths = useMemo(() => trajectoryShape(trajectory), [trajectory])
  // 与航线库共用缓存：保存回执即为新版本，不等待下一轮 viewer 聚合刷新。
  const savedStore = useRoutes(geometry.id).data?.route_store
  const schema = useConfigSchema()
  const sightings = useSightings(geometry.id)
  const eggs = useEggs(geometry.id)
  const discoveryReviews = useDiscoveryReviews(geometry.id)
  const trackDisplay = useEngine((s) => s.trackDisplay)
  const runGeneration = useEngine((s) => s.runGeneration)
  const followPlayer = useUi((s) => s.followPlayer)
  const quickScanOn = useMemo(() => {
    const items = schema.data?.categories?.flatMap((category) => category.items) ?? []
    return items.find((item) => item.key === '快速扫描刷新')?.value === true
  }, [schema.data])
  const selected = useMemo(() => {
    const items = schema.data?.categories?.flatMap((category) => category.items) ?? []
    const value = (key: string) => items.find((item) => item.key === key)?.value
    const raw = value('巡航航线')
    if (Array.isArray(raw) && raw.length === 0) return new Set<string>()
    return plannedRouteIds(value('运行模式'), value('扫描方式'), raw, savedStore)
  }, [schema.data, savedStore])
  const colors = useMemo(() => Object.fromEntries((defs.data?.layers ?? []).map((d) => [d.key, d.color])), [defs.data])
  useEffect(
    () => guideRef.current?.setDisplay(layers, { grid: colors.grid ?? '#94a3b8', origin: colors.origin ?? '#e2e8f0' }),
    [layers, colors],
  )
  const officialLayerKeys = useMemo(
    () => [
      'officialEggs',
      'colTrees',
      'colBuild',
      'colFlower',
      'colHerb',
      'colFood',
      'colBerry',
      'colOther',
      'colChest',
      'colDailyChest',
      'colCollection',
      'colPuzzle',
      'colChallenge',
    ] as const,
    [],
  )
  const anyOfficialVisible = officialLayerKeys.some((k) => layers[k] === true) || layers.visitedEggs === true
  const officialPoints = useOfficialPoints(geometry.id, anyOfficialVisible)
  const hiddenCollectibles = useUi((state) => state.hiddenCollectibles[geometry.id])
  const collectibleIcons = useUi((state) => state.collectibleIcons[geometry.id])
  useEffect(() => {
    const data = officialPoints.data?.layers
    const iconMap = officialPoints.data?.icon_map ?? {}
    const hiddenSet = new Set(hiddenCollectibles ?? [])
    const iconSet = new Set(collectibleIcons ?? [])
    const upm = geometry.units_per_meter || 3.2768
    const eggVisitRadius = Math.max(
      viewer.data?.report_coverage?.radius_units ?? 0,
      viewer.data?.coverage?.radius_units ?? 0,
      78 * upm,
    )
    const r2 = eggVisitRadius * eggVisitRadius
    const dist2ToSeg = (ex: number, ey: number, x1: number, y1: number, x2: number, y2: number): number => {
      const sx = x2 - x1, sy = y2 - y1
      const l2 = sx * sx + sy * sy
      if (l2 <= 1e-6) return (ex - x1) * (ex - x1) + (ey - y1) * (ey - y1)
      const t = Math.max(0, Math.min(1, ((ex - x1) * sx + (ey - y1) * sy) / l2))
      const px = x1 + t * sx, py = y1 + t * sy
      return (ex - px) * (ex - px) + (ey - py) * (ey - py)
    }
    const visitedPaths: [number, number][][] = []
    for (const rec of Object.values(viewer.data?.visited ?? {})) {
      const path = (rec as { path?: unknown }).path
      if (!Array.isArray(path) || !path.length) continue
      const pts: [number, number][] = []
      for (const pt of path) {
        if (Array.isArray(pt) && pt.length >= 2 && typeof pt[0] === 'number' && typeof pt[1] === 'number') {
          pts.push([pt[0], pt[1]])
        }
      }
      if (pts.length) visitedPaths.push(pts)
    }
    const checkTraj = (ex: number, ey: number, list: typeof trajectory): boolean => {
      for (let i = 0; i < list.length; i++) {
        const p = list[i]
        const dx = ex - p.x, dy = ey - p.y
        if (dx * dx + dy * dy <= r2) return true
        if (i + 1 < list.length && !list[i + 1].break_before && list[i + 1].segment_id === p.segment_id) {
          const q = list[i + 1]
          if (dist2ToSeg(ex, ey, p.x, p.y, q.x, q.y) <= r2) return true
        }
      }
      return false
    }
    const traj = viewer.data?.trajectory ?? []
    const persistedScanTrail = viewer.data?.persistent_scan_trail ?? []
    const defaultScanRadiusM = persistentCoverage === '90m' ? 90 : 60
    const checkPersistentTrail = (ex: number, ey: number, list: [number, number, number?][]): boolean => {
      for (const pt of list) {
        const dx = ex - pt[0], dy = ey - pt[1]
        const rm = typeof pt[2] === 'number' && Number.isFinite(pt[2]) && pt[2] > 0 ? pt[2] : defaultScanRadiusM
        const pr = rm * upm
        if (dx * dx + dy * dy <= pr * pr) return true
      }
      return false
    }
    const isEggVisited = (ex: number, ey: number): boolean => {
      if (trajectory.length && checkTraj(ex, ey, trajectory)) return true
      if (traj.length && traj !== trajectory && checkTraj(ex, ey, traj)) return true
      if (persistedScanTrail.length && checkPersistentTrail(ex, ey, persistedScanTrail)) return true
      if (manualObservation.scanTrail.length && checkPersistentTrail(ex, ey, manualObservation.scanTrail)) return true
      for (const path of visitedPaths) {
        if (path.length === 1) {
          const dx = ex - path[0][0], dy = ey - path[0][1]
          if (dx * dx + dy * dy <= r2) return true
        } else {
          for (let i = 0; i + 1 < path.length; i++) {
            if (dist2ToSeg(ex, ey, path[i][0], path[i][1], path[i + 1][0], path[i + 1][1]) <= r2) return true
          }
        }
      }
      return false
    }
    let cancelled = false
    groups.current.visitedEggs?.clearLayers()
    for (const key of officialLayerKeys) {
      const group = groups.current[key]
      if (!group) continue
      group.clearLayers()
      const showUnvisitedEggs = key === 'officialEggs' && layers.officialEggs === true
      const showVisitedEggs = key === 'officialEggs' && layers.visitedEggs === true
      if (key === 'officialEggs') {
        if ((!showUnvisitedEggs && !showVisitedEggs) || !data) continue
      } else if (layers[key] !== true || !data) {
        continue
      }
      const pts = data[key]
      if (!pts?.length) continue
      const baseFillColor = colors[key] ?? '#94a3b8'
      const eggVisitedColor = colors.visitedEggs ?? '#a3e635'
      for (const [x, y, name, alt] of pts) {
        const displayName = name || key
        if (key !== 'officialEggs' && hiddenSet.has(displayName)) continue
        const eggVisited = key === 'officialEggs' && isEggVisited(x, y)
        if (key === 'officialEggs') {
          if (eggVisited && !showVisitedEggs) continue
          if (!eggVisited && !showUnvisitedEggs) continue
        }
        const targetGroup = key === 'officialEggs' && eggVisited ? (groups.current.visitedEggs ?? group) : group
        const fillColor = eggVisited ? eggVisitedColor : baseFillColor
        const iconKey = key === 'officialEggs' ? 'egg' : iconMap[displayName]
        const useIcon = Boolean(iconKey && (iconSet.has(displayName) || (key === 'officialEggs' && iconSet.has('__officialEggs__'))))
        const marker = useIcon && iconKey ? (() => {
          const element = document.createElement('span')
          element.className = 'grid size-7 place-items-center rounded-full border-2 bg-card shadow-sm'
          element.style.borderColor = key === 'officialEggs' ? fillColor : ''
          if (eggVisited) element.style.boxShadow = `0 0 0 1.5px ${fillColor}55, 0 2px 5px rgba(0,0,0,0.32)`
          element.textContent = displayName.slice(0, 1)
          void portraitSource(iconKey).then((url) => {
            if (cancelled || !url) return
            const image = document.createElement('img')
            image.src = url
            image.alt = displayName
            image.className = 'size-5 object-contain'
            element.replaceChildren(image)
          })
          return L.marker(toLatLng(x, y), {
            pane: 'spawnsPane',
            icon: L.divIcon({ html: element, className: '', iconSize: [28, 28], iconAnchor: [14, 14] }),
          })
        })() : L.circleMarker(toLatLng(x, y), {
          pane: 'spawnsPane',
          radius: key === 'officialEggs' ? (eggVisited ? 4.8 : 4.2) : 3.5,
          color: '#0b0f14',
          weight: 1.2,
          fillColor,
          fillOpacity: 0.92,
        })
        const zText = typeof alt === 'number' && Number.isFinite(alt) ? ` · Z ${(alt * upm).toFixed(0)}` : ''
        const visitTag = eggVisited ? ' · 今日已访问' : ''
        marker.bindTooltip(tooltip(`${displayName}${visitTag}${zText}`), { direction: 'top', opacity: 0.94 })
        marker.addTo(targetGroup)
      }
    }
    return () => { cancelled = true }
  }, [officialPoints.data, layers, colors, officialLayerKeys, hiddenCollectibles, collectibleIcons, geometry.units_per_meter, trajectory, viewer.data?.trajectory, viewer.data?.visited, viewer.data?.persistent_scan_trail, viewer.data?.coverage?.radius_units, viewer.data?.report_coverage?.radius_units, manualObservation.scanTrail, persistentCoverage])
  const macroPlanVisible = layers.macroPlan === true
  const macroPlan = useMacroPlan(geometry.id, macroPlanVisible)
  useEffect(() => {
    const group = groups.current.macroPlan
    if (!group) return
    group.clearLayers()
    if (!macroPlanVisible || !macroPlan.data?.routes?.length) return
    const palette = ['#38bdf8', '#fbbf24', '#34d399', '#f472b6', '#a78bfa', '#fb923c', '#2dd4bf', '#f87171', '#a3e635', '#60a5fa']
    macroPlan.data.routes.forEach((route, idx) => {
      const color = palette[idx % palette.length]
      const pts: L.LatLngExpression[] = [
        toLatLng(route.tp_landing_xy[0], route.tp_landing_xy[1]),
        ...route.waypoints.map((w) => toLatLng(w.x, w.y)),
      ]
      const warn = route.distance_m > 500 ? ' ⚠长段' : route.is_highland ? ' ⛰高地' : ''
      const elev =
        typeof route.climb_m === 'number' && typeof route.drop_m === 'number'
          ? ` · +${Math.round(route.climb_m)}/-${Math.round(route.drop_m)}m`
          : ''
      const label = `[${route.id}] ${route.name} · ${route.distance_m}m${elev} (~${route.est_seconds}s) · ${route.kibos_covered}奇波/${route.eggs_covered}蛋${warn}`
      L.polyline(pts, {
        color,
        weight: 2.6,
        opacity: 0.88,
        dashArray: route.distance_m > 500 ? '8 6' : '6 4',
      })
        .bindTooltip(tooltip(label), { sticky: true, opacity: 0.95 })
        .addTo(group)
      route.waypoints.forEach((w, wi) => {
        L.circleMarker(toLatLng(w.x, w.y), {
          radius: wi === route.waypoints.length - 1 ? 4.8 : 3.6,
          color: '#0f172a',
          weight: 1.2,
          fillColor: color,
          fillOpacity: 0.95,
        })
          .bindTooltip(tooltip(`${label} · 点${wi + 1}/${route.waypoints.length}`), { direction: 'top', opacity: 0.95 })
          .addTo(group)
      })
    })
  }, [macroPlan.data, macroPlanVisible])

  // 巢穴目录仍可在发现面板查看；地图只画实际检测到且允许定位的蛋。
  const portraitSelections = useUi((state) => state.portraitSpecies[geometry.id])
  const replacementKey = useMemo(() => (layers.sightings === false ? [] : sightings.data?.groups ?? [])
    .filter((item) => located(item) && isFresh(item, refreshCycle) && item.fixed_site_id)
    .map((item) => item.fixed_site_id).sort().join('|'), [layers.sightings, sightings.data, refreshCycle])
  const replacementSites = useMemo(() => new Set(replacementKey.split('|').filter(Boolean)), [replacementKey])

  // 目录/访问状态与实时目标分开更新；2秒目标轮询不拆5000个点和键盘监听器。
  useEffect(() => {
    const g = groups.current
    if (!mapRef.current || !g.spawns) return
    for (const key of ['bounds', 'tp']) g[key].clearLayers()
    const color = (key: string) => colors[key] ?? '#63b6ff'
    // 边界只画线、不响应鼠标：Canvas 渲染下 fill:false 的多边形内部仍算命中，
    // 鼠标在边界内任意位置都会在中心弹出“地图边界”气泡（用户实测）。
    if (geometry.boundary.length)
      L.polygon(
        geometry.boundary.map(([x, y]) => toLatLng(x, y)),
        { color: color('bounds'), weight: 1.5, fill: false, dashArray: '6 4', interactive: false },
      ).addTo(g.bounds)
    for (const hole of geometry.holes ?? [])
      L.polygon(
        hole.map(([x, y]) => toLatLng(x, y)),
        { color: '#ff5964', weight: 1.5, fillOpacity: 0.12 },
      )
        .bindTooltip('禁区：不可穿越')
        .addTo(g.bounds)
    for (const [points, label, kind] of [
      [geometry.teleports, '传送点', 'teleport'],
      [geometry.bosses, 'Boss', 'boss'],
    ] as const) {
      for (const [index, p] of points.entries()) {
        const marker = L.marker(toLatLng(p.x, p.y), {
          icon: L.divIcon({
            html: landmarkSymbol(kind, color('tp')),
            className: 'map-landmark',
            iconSize: [24, 24],
            iconAnchor: [12, 12],
          }),
          keyboard: true,
          bubblingMouseEvents: false,
          title: `${label} · ${p.name}`,
        })
        const upm = geometry.units_per_meter || 3.2768
        const zText = typeof p.z === 'number' ? ` · Z ${(p.z * upm).toFixed(0)}` : ''
        const point = { id: `${kind}:${index}`, mapId: geometry.id, kind, name: p.name, x: p.x, y: p.y, z: p.z }
        let unbindKeys: (() => void) | undefined
        marker
          .on('add', () => {
            unbindKeys?.()
            const element = marker.getElement()
            element?.setAttribute('aria-label', `${label} · ${p.name}`)
            if (element) unbindKeys = bindLandmarkKeys(element, () => inspectPoint(point))
          })
          .on('remove', () => {
            unbindKeys?.()
            unbindKeys = undefined
          })
          .bindTooltip(tooltip(`${label} · ${p.name}${zText}`))
          .on('click', event => { consumeMapEvent(event); inspectPoint(point) })
          .addTo(g.tp)
      }
    }
    // 不可TP的小Boss：比刷新点（3.5px）大一圈的黄点；这些坐标的图标扫描时直接屏蔽。
    for (const [index, p] of (geometry.minor_bosses ?? []).entries()) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue
      const upm = geometry.units_per_meter || 3.2768
      const zText = typeof p.z === 'number' ? ` · Z ${(p.z * upm).toFixed(0)}` : ''
      const point = {
        id: `minor-boss:${index}`,
        mapId: geometry.id,
        kind: 'boss' as const,
        category: 'Boss',
        name: p.name,
        x: p.x,
        y: p.y,
        z: p.z,
      }
      L.circleMarker(toLatLng(p.x, p.y), {
        radius: 6.5,
        weight: 1.5,
        color: '#0b0f14',
        fillColor: '#f5c542',
        fillOpacity: 0.95,
      })
        .bindTooltip(tooltip(`Boss · ${p.name}${zText}`))
        .on('click', event => { consumeMapEvent(event); inspectPoint(point) })
        .addTo(g.tp)
    }
  }, [geometry, colors])

  useEffect(() => {
    const g = groups.current
    if (!mapRef.current || !g.spawns) return
    g.spawns.clearLayers()
    g.visited.clearLayers()
    const color = (key: string) => colors[key] ?? '#63b6ff'
    const visitedMap = viewer.data?.visited ?? {}
    const visitedCoords: [number, number][] = []
    for (const sp of geometry.spawns) {
      if (sp.point_id in visitedMap) visitedCoords.push([sp.x, sp.y])
    }
    let cancelled = false
    for (const p of displaySpawns(geometry)) {
      const habitat = habitatForSpawn(p, geometry)
      if (habitat?.site_ids.some((id) => replacementSites.has(id))) continue
      const visited =
        p.point_id in visitedMap ||
        Boolean(habitat?.site_ids.some((id) => id in visitedMap)) ||
        visitedCoords.some(([vx, vy]) => Math.hypot(vx - p.x, vy - p.y) <= 3.0)
      const portrait = selectedPortrait(habitat, portraitSelections ?? [])
      const statusColor = color(visited ? 'visited' : 'spawns')
      const speciesNames = habitat ? [...new Set(habitat.species.map((item) => item.name).filter(Boolean))] : []
      const name = speciesNames.length
        ? `奇波栖息地 · ${speciesNames.join('、')}`
        : p.name && !p.name.startsWith('未知种类')
          ? p.name
          : '奇波刷新点'
      const marker = portrait ? (() => {
        const element = document.createElement('span')
        element.className = 'grid size-8 place-items-center rounded-full border-2 bg-card shadow-sm transition-transform duration-150 hover:scale-110'
        element.style.borderColor = statusColor
        element.style.boxShadow = visited
          ? `0 0 0 1.5px ${statusColor}55, 0 2px 5px rgba(0,0,0,0.32)`
          : '0 2px 5px rgba(0,0,0,0.28)'
        element.textContent = portrait.name.slice(0, 1)
        void portraitSource(portrait.portrait_key).then((url) => {
          if (cancelled || !url) return
          const image = document.createElement('img')
          image.src = url; image.alt = portrait.name; image.className = 'size-6 rounded-full object-contain'
          element.replaceChildren(image)
        })
        return L.marker(toLatLng(p.x, p.y), {
          pane: 'spawnsPane',
          zIndexOffset: visited ? 120 : 100,
          icon: L.divIcon({ html: element, className: '', iconSize: [32, 32], iconAnchor: [16, 16] }),
        })
      })() : L.circleMarker(toLatLng(p.x, p.y), {
        pane: 'spawnsPane',
        radius: visited ? 4.5 : 3.8, weight: 1.2, color: '#0b0f14',
        fillColor: statusColor, fillOpacity: 0.92,
      })
      const zVal = typeof p.z === 'number' ? p.z : typeof habitat?.z === 'number' ? habitat.z : undefined
      const upm = geometry.units_per_meter || 3.2768
      const zText = typeof zVal === 'number' ? ` · Z ${(zVal * upm).toFixed(0)}` : ''
      const visitTag = visited ? ' · 今日已访问' : ''
      marker.bindTooltip(tooltip(`${name}${visitTag} · ${p.x.toFixed(0)}, ${p.y.toFixed(0)}${zText}`))
        .on('click', event => { consumeMapEvent(event); inspectPoint({ id: p.point_id, mapId: geometry.id, name,
          category: '奇波栖息地', kind: 'spawn', x: p.x, y: p.y, z: zVal, habitat }) })
        .addTo(g[visited ? 'visited' : 'spawns'])
    }
    return () => { cancelled = true }
  }, [geometry, colors, viewer.data?.visited, portraitSelections, replacementSites])

  const target = historic ? viewer.data?.current_target : activePlan ? snapshot.patrol?.current_target : null
  const targetX = target?.x, targetY = target?.y
  useEffect(() => {
    const g = groups.current
    if (!mapRef.current || !g.target) return
    g.target.clearLayers()
    const color = (key: string) => colors[key] ?? '#63b6ff'
    if (!editing && !recording && targetX !== undefined && targetY !== undefined && Number.isFinite(targetX) && Number.isFinite(targetY))
      L.circleMarker(toLatLng(targetX, targetY), { radius: 8, color: color('target'), weight: 3, fillOpacity: 0.3 })
        .bindTooltip(historic ? '记录目标' : '当前目标')
        .addTo(g.target)
        .bringToBack()
  }, [targetX, targetY, colors, editing, recording, historic])

  useEffect(() => {
    const map = mapRef.current
    const g = groups.current
    if (!map || !g.spawns) return
    for (const key of [
      'diagnostics',
      'planned',
      'coverage',
      'otherRoutes',
      'sightings',
      'eggs',
      'weakSignals',
    ])
      g[key].clearLayers()
    const color = (key: string) => colors[key] ?? '#63b6ff'
    const coverage: CoverageSpec[] = []
    const band = (
      path: WorldPoint[],
      radius: number,
      target: CoverageSpec['layer'],
      shade: string,
      key: string = target,
      cornerRadius?: number,
    ) => {
      if (!path.length || !Number.isFinite(radius) || radius <= 0) return
      const existing = coverage.find(
        (item) => item.id === key && item.radius === radius && item.cornerRadius === cornerRadius && item.color === shade,
      )
      if (existing) existing.paths.push(path)
      else coverage.push({ id: key, layer: target, paths: [path], radius, cornerRadius, color: shade })
    }
    const live = active && !historic && !editing && !recording
    const upmPlan = geometry.units_per_meter || 3.2768
    const idleBaseRadius = viewer.data?.coverage.radius_units ?? 0
    const idleRadius = idleBaseRadius > 0 ? idleBaseRadius * (78 / 45) : 78 * upmPlan
    const radius = historic ? (viewer.data?.report_coverage?.radius_units ?? 0)
      : live ? (activePlan?.coverage_radius_units ?? 0) : idleRadius
    // 计划覆盖默认按 78m 半径，仅转弯角度 > 90° 的急弯处平滑收窄至 55m
    const cornerRadius = !historic && radius > 0 ? radius * (55 / 78) : undefined
    const allSaved = savedStore?.routes ?? []
    const hasQsRoutes = allSaved.some((r) => r.id.startsWith('qs-'))
    const idleRoutes = hasQsRoutes
      ? allSaved.filter((r) => {
          if (selected.has(r.id) || r.id === hoverRoute) return true
          if (quickScanOn) return !/^\d+$/.test(r.id)
          return !r.id.startsWith('qs-')
        })
      : allSaved
    const displayedRoutes = recording ? [] : historic
      ? (viewer.data?.planned_routes.map(r => ({ ...r, id: r.route_id })) ?? [])
      : editing ? (draftRoute ? [draftRoute] : [])
        : live ? (activePlan ? [{ id: activePlan.route_id, name: activePlan.name, waypoints: activePlan.waypoints }] : [])
          : idleRoutes
    for (const [i, r] of displayedRoutes.entries()) {
      const paths: PlannedWaypoint[][] = live && activePlan ? activePatrolPaths(activePlan)
        : r === draftRoute && draftPaths ? draftPaths : routePaths<PlannedWaypoint>(r)
      const planned = historic || editing || live || selected.has(r.id)
      const hovered = !live && r.id === hoverRoute
      for (const path of paths) {
        if (planned) band(path, radius, 'coverage', color('coverage'), 'coverage', cornerRadius)
        else band(path, radius, 'otherRoutes', defs.data?.rainbow[i % (defs.data?.rainbow.length || 1)] ?? color('otherRoutes'), `other:${r.id}`, cornerRadius)
      }
      if (!planned && !hovered) continue
      if (!live && !editing && !historic && isRecordedRoute(r)) {
        for (const [p, label] of recordedMarkers<PlannedWaypoint>(r, paths)) {
          const isGather = (p.gather_seconds ?? 0) > 0
          L.circleMarker(toLatLng(p.x, p.y), isGather
            ? { radius: 7, color: '#059669', fillColor: '#10b981', weight: 2.5, fillOpacity: .95 }
            : { radius: 5, color: color('planned'), weight: 2, fillOpacity: .8 })
            .bindTooltip(tooltip(`${r.name} · ${label}`)).addTo(g.planned)
        }
      }
      if (!editing && !historic && planned && !isRecordedRoute(r)) {
        const wps = (r.waypoints ?? []) as PlannedWaypoint[]
        const savedForSmooth = live ? allSaved.find((sr) => sr.id === r.id) : undefined
        const smoothSource = savedForSmooth && !isRecordedRoute(savedForSmooth)
          ? {
              waypoints: (savedForSmooth.waypoints ?? []) as PlannedWaypoint[],
              actions_version: savedForSmooth.actions_version === 1 ? (1 as const) : undefined,
              name: savedForSmooth.name || r.name,
            }
          : {
              waypoints: wps,
              actions_version: 'actions_version' in r && r.actions_version === 1 ? (1 as const) : undefined,
              name: r.name,
            }
        addSmoothEndMarkers(g.planned, smoothSource, onPatrolPage ? color('planned') : undefined)
        for (const [wpIdx, p] of wps.entries()) {
          if (typeof p.x !== 'number' || typeof p.y !== 'number') continue
          const wpTitle = p.name ? ` (${p.name})` : ''
          L.circleMarker(toLatLng(p.x, p.y), {
            radius: 4.5,
            color: color('planned'),
            fillColor: color('planned'),
            fillOpacity: .95,
            weight: 1.5,
          })
            .bindTooltip(tooltip(`${r.name} · 航点 ${wpIdx + 1}${wpTitle}`))
            .addTo(g.planned)
        }
      }
      for (const leg of paths.flatMap(path => routeLegs(path))) {
        const endWp = leg.points[leg.points.length - 1] as PlannedWaypoint | undefined
        const endUnconfirmed = endWp?.status === 'unconfirmed'
        const endMissed = historic && !endUnconfirmed && endWp?.reached !== true
        L.polyline(
          leg.points.map((point) => toLatLng(point.x, point.y)),
          {
            color: hovered ? '#ffffff' : endMissed ? 'var(--destructive)' : color('planned'),
            weight: hovered ? 4 : 3,
            dashArray: leg.ground ? '3 5' : endMissed ? '4 4' : planned ? undefined : '6 6',
          },
        )
          .bindTooltip(tooltip(`${r.name} · ${leg.ground ? '陆行到达段' : '飞行到达段'}${endMissed ? '（未到达段）' : historic && endUnconfirmed ? '（未记录逐点到达）' : ''}`), { sticky: true })
          .addTo(g.planned)
      }
      if (historic)
        for (const [index, point] of (r.waypoints as PlannedWaypoint[]).entries()) {
          const reached = point.reached === true
          const status = point.status ?? (reached ? 'reached' : 'unreached')
          const label = document.createElement('span')
          if (status === 'skipped') {
            label.className = 'map-waypoint map-waypoint-skipped'
          } else if (status === 'target') {
            label.className = 'map-waypoint map-waypoint-target'
          } else if (status !== 'unconfirmed' && (status === 'unreached' || !reached)) {
            label.className = 'map-waypoint map-waypoint-unreached'
          } else {
            label.className = 'map-waypoint'
          }
          label.textContent = `${i + 1}.${index + 1}`
          const statusText = status === 'skipped'
            ? `【已跳过${point.skip_reason ? `: ${point.skip_reason}` : ''}】`
            : status === 'target'
              ? '【中断目标点·未到达】'
              : status === 'unconfirmed' ? '【未记录逐点到达】'
                : !reached || status === 'unreached' ? '【未到达】'
                : point.arrival_evidence === 'native_sift_ordered_cross_section' ? '【沿录制航段通过】' : '【已到达】'
          const wpName = point.name ? ` (${point.name})` : ''
          const action = altitudeAction(point)
          addAltitudeBadges(label, action)
          const summary = `${r.name} · 历史航点 ${index + 1}${wpName} ${statusText}${action ? ` · 计划：${action.description}` : ''}`
          L.marker(toLatLng(point.x, point.y), {
            title: summary,
            icon: L.divIcon({ html: label, className: '', iconSize: [24, 24], iconAnchor: [12, 12] }),
          })
            .bindTooltip(tooltip(summary))
            .addTo(g.planned)
        }
    }
    if (editing)
      for (const [index, route] of idleRoutes.entries()) {
        if (route.id !== draftRoute?.id) for (const path of routePaths(route))
          band(path, radius, 'otherRoutes', defs.data?.rainbow[index % (defs.data?.rainbow.length || 1)] ?? color('otherRoutes'), `other:${route.id}`, cornerRadius)
      }
    coverageRef.current?.setData(coverage, geometry)
    // 历史不叠加当前TP缓存；只从相应报告绘制已接受的实测残差。
    if (!historic && !recording)
      for (const profile of tpDiagnostics(viewer.data?.tp_profiles, geometry)) {
        const label = document.createElement('span')
        label.className = 'grid size-6 place-items-center rounded-full border-2 border-white bg-background text-white'
        const arrow = document.createElement('span')
        arrow.textContent = profile.heading === null ? '?' : '▲'
        if (profile.heading !== null) arrow.style.transform = `rotate(${headingRotation(profile.heading)}deg)`
        label.append(arrow)
        const details = {
          来源: `${profile.source}；不是当前会话的新定位证据`,
          目录坐标: `${profile.catalog.x}, ${profile.catalog.y}`,
          历史方向: profile.heading === null ? '未确认，不画方向' : `${profile.heading}°（东0/北90） · ${profile.sameArrivalHeading ? '同次落地快照' : '非同帧历史方向'}`,
          方向来源: profile.headingSource,
          捕获时刻: profile.capturedAt === null ? '源档未提供' : String(profile.capturedAt),
          独立会话: profile.sessions,
          样本时间: new Date(profile.timestamp * 1000).toLocaleString('zh-CN'),
          方向质量标记: profile.qualityAccepted ? '源档通过' : '未通过',
          '方向评分（源样本）': profile.qualityScore ?? '未提供',
          '相机标识（源样本）': profile.cameraId ?? '未提供',
          '定位不确定度（世界单位）': profile.uncertainty ?? '未提供',
          离散度口径: '源档各会话统计，未按当前相机重算',
          位置离散度: profile.positionSpread ?? '未提供',
          方向离散度: profile.headingSpread ?? '未提供',
          源档一致性: profile.sourceConsistent ? '重复观测一致，非永久保证' : '未确认固定',
        }
        L.marker(toLatLng(profile.point.x, profile.point.y), {
          icon: L.divIcon({ html: label, className: '', iconSize: [24, 24], iconAnchor: [12, 12] }),
        })
          .bindTooltip(tooltip('TP缓存实测落点（非当前证据），点击看会话/质量'))
          .on('click', () =>
            inspectPoint({
              id: profile.id,
              mapId: geometry.id,
              name: 'TP缓存最近实测',
              kind: 'tp-observation',
              ...profile.point,
              source: `${profile.source}（历史观测，不是当前定位）`,
              details,
            }),
          )
          .addTo(g.diagnostics)
      }
    if (!editing && !recording && (historic || !active))
      for (const error of motionDiagnostics(viewer.data?.estimation_errors, geometry.id)) {
        L.polyline([toLatLng(error.predicted.x, error.predicted.y), toLatLng(error.measured.x, error.measured.y)], {
          color: '#ff91ce',
          weight: 1.5,
          dashArray: '3 5',
          interactive: false,
        }).addTo(g.diagnostics)
        L.circleMarker(toLatLng(error.predicted.x, error.predicted.y), {
          radius: 3,
          color: '#ff5964',
          weight: 1,
          fillOpacity: 0.3,
        })
          .bindTooltip(tooltip('报告估计位置，非实测'))
          .addTo(g.diagnostics)
        L.circleMarker(toLatLng(error.measured.x, error.measured.y), {
          radius: 5,
          color: '#4bd2ac',
          weight: 2,
          fillOpacity: 0.2,
        })
          .bindTooltip(tooltip(`报告实测端点 · 残差${error.distance.toFixed(1)}世界单位`))
          .on('click', () =>
            inspectPoint({
              id: error.id,
              mapId: geometry.id,
              name: '估计与实测残差',
              kind: 'motion-error',
              ...error.measured,
              source: '选定报告中已接受的独立端点；非当前定位',
              details: {
                估计坐标: `${error.predicted.x}, ${error.predicted.y}`,
                残差X: error.dx,
                残差Y: error.dy,
                '残差距离（世界单位）': error.distance,
              },
            }),
          )
          .addTo(g.diagnostics)
      }
    let cancelledIcons = false
    const reviewMap = discoveryReviews.data?.reviews ?? {}
    const roughPosition = (item: typeof sightings.data extends { groups: (infer T)[] } | undefined ? T : never): [number, number] | null => {
      const candidates = [item.estimated_position, item.player_pose, item.estimated_player_pose]
      for (const c of candidates) {
        if (Array.isArray(c) && c.length === 2 && c.every((v) => typeof v === 'number' && Number.isFinite(v))) {
          return c as [number, number]
        }
      }
      return null
    }
    const hoverTimers: number[] = []
    for (const [data, key] of [
      [sightings.data, 'sightings'],
      [eggs.data, 'eggs'],
    ] as const) {
      const rawPool = key === 'eggs'
        ? (() => {
            const groups = data?.groups ?? []
            const seenRefs = new Set(groups.flatMap((g) => g.members?.map((m) => m.ref) ?? [g.ref]))
            const pending = (data?.pending ?? []).filter((p) => !seenRefs.has(p.ref))
            return [...groups, ...pending]
          })()
        : (data?.groups ?? [])
      const visibleGroups = rawPool.filter((item) => {
        if (!located(item) && !roughPosition(item)) return false
        // 特殊奇波按北京时间每日 04:00 刷新，过期记录自动从地图隐藏（仍保留在「发现」历史列表）
        if (key === 'sightings' && !isFresh(item, refreshCycle)) return false
        const rkey = `${key}:${item.group_id ?? item.ref}`
        const rev = reviewMap[rkey]
        if (rev && (rev.status === 'false_positive' || rev.status === 'captured')) return false
        return true
      })
      const drawnSites = new Set<string>()
      for (const item of visibleGroups) {
        const isLoc = located(item)
        const pos = isLoc ? item.position : roughPosition(item)
        if (!pos) continue
        const siteId = isLoc && key === 'sightings' ? item.fixed_site_id : undefined
        if (siteId && drawnSites.has(siteId)) continue
        if (siteId) drawnSites.add(siteId)
        const siteCount = siteId ? visibleGroups.filter((other) => other.fixed_site_id === siteId).length : 1
        const isUnknownFlash = (item as { classification?: string }).classification === 'unknown_flashing'
        const isSuspected = !isUnknownFlash && (!isLoc || Boolean(item.suspected) || Boolean((item as { boss_suspect?: unknown }).boss_suspect))
        const isRegionMerged = !isUnknownFlash && Boolean(item.region_merged)
        const regionSiteCount = Number(item.region_site_count ?? 0)
        const isEggDiscovery = key === 'eggs'
        const candidateSpecies = key === 'sightings' && !isUnknownFlash
          ? speciesForDiscovery(geometry, item.fixed_site_id, pos, item.fixed_site_label)
          : []
        const el = document.createElement('span')
        el.className = `map-discovery map-discovery-marker ${isEggDiscovery ? 'map-egg' : ''} ${isRegionMerged ? 'map-discovery-region' : ''} ${isSuspected || isUnknownFlash ? 'map-suspected' : ''}`.trim()
        el.style.position = 'relative'
        // 发现图标（特殊奇波与奇波蛋）统一使用浅橙底 + 橙描边，与官方点位图标清晰区分
        el.style.borderColor =
          isUnknownFlash ? '#f59e0b' : key === 'eggs' ? '#fb923c' : isFresh(item, refreshCycle) ? '#fb923c' : '#fdba74'
        if (isSuspected || isUnknownFlash) {
          el.style.opacity = isUnknownFlash ? '0.78' : '0.58'
          el.style.borderStyle = 'dashed'
        }
        if (isLoc && !isSuspected && !isUnknownFlash && (key === 'eggs' || isFresh(item, refreshCycle)))
          el.style.boxShadow = '0 0 0 2px rgba(251, 146, 60, 0.45), 0 2px 6px rgba(0, 0, 0, 0.28)'
        let baseImgEl: HTMLImageElement | null = null
        let hoverAvatarEl: HTMLImageElement | null = null
        const portraitUrls: string[] = []
        if (isUnknownFlash) {
          el.textContent = '?'
          el.style.fontWeight = '700'
          el.style.fontSize = '15px'
          el.style.color = '#f59e0b'
          el.style.background = 'rgba(24, 24, 27, 0.78)'
        } else {
          el.textContent = key === 'eggs' ? '◇' : isSuspected ? '?' : '!'
          void portraitSource(key === 'eggs' ? 'egg' : 'special').then((url) => {
            if (cancelledIcons || !url) return
            const image = document.createElement('img')
            image.src = url; image.alt = key === 'eggs' ? '奇波蛋' : '特殊奇波'
            const imgPx = isEggDiscovery ? (isRegionMerged ? 26 : 18) : (isRegionMerged ? 33 : 22)
            image.width = imgPx; image.height = imgPx
            image.style.cssText = `width:${imgPx}px;height:${imgPx}px;object-fit:contain;transition:opacity 280ms ease;opacity:1;`
            baseImgEl = image
            const avatarPx = isRegionMerged ? 36 : 24
            const avatar = document.createElement('img')
            avatar.alt = '奇波头像'
            avatar.width = avatarPx; avatar.height = avatarPx
            avatar.style.cssText = `position:absolute;inset:0;margin:auto;width:${avatarPx}px;height:${avatarPx}px;border-radius:9999px;object-fit:contain;transition:opacity 280ms ease;opacity:0;pointer-events:none;`
            hoverAvatarEl = avatar
            el.replaceChildren(image, avatar)
            if (isSuspected) {
              const q = document.createElement('span')
              q.textContent = '?'
              q.className = 'absolute -right-1 -top-1 rounded-full bg-warning px-1 text-[10px] font-bold text-warning-foreground'
              el.append(q)
            } else if (siteCount > 1) {
              const badge = document.createElement('span')
              badge.textContent = String(siteCount)
              badge.className = 'absolute -right-1 -top-1 rounded-full bg-primary px-1 text-[10px] text-primary-foreground'
              el.append(badge)
            }
          })
          // 预加载该点可能刷出的奇波头像，悬停时渐变切换（多物种则轮播）
          if (key === 'sightings' && candidateSpecies.length) {
            const seenKeys = new Set<string>()
            for (const sp of candidateSpecies) {
              const pk = sp.portrait_key
              if (!pk || seenKeys.has(pk)) continue
              seenKeys.add(pk)
              void portraitSource(pk).then((u) => {
                if (!cancelledIcons && u && !portraitUrls.includes(u)) portraitUrls.push(u)
              })
            }
          }
        }
        const speciesList = [
          ...new Set(candidateSpecies.map((s) => s.name?.trim()).filter((n): n is string => Boolean(n) && n.toLowerCase() !== 'special')),
        ]
        const runTag = (item.evidence_run_id ?? item.run_id ?? '').trim()
        const seenTs = typeof item.last_seen === 'number' && Number.isFinite(item.last_seen)
          ? item.last_seen
          : typeof item.first_seen === 'number' && Number.isFinite(item.first_seen)
            ? item.first_seen
            : null
        const timeText = seenTs !== null
          ? new Date(seenTs * 1000).toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })
          : ''
        const kindText = isUnknownFlash ? '未知闪烁目标' : key === 'eggs' ? '奇波蛋' : '特殊奇波'
        const bearingText = (isSuspected || isUnknownFlash) && typeof item.bearing_deg === 'number' && Number.isFinite(item.bearing_deg)
          ? `${Math.round(((item.bearing_deg % 360) + 360) % 360)}°`
          : ''
        const ocrDist = (item as { ocr_distance_m?: number | null }).ocr_distance_m
        const isWorldFallback = (item as { classification?: string }).classification === 'world_buoy_fallback'
        const distText = typeof ocrDist === 'number' && Number.isFinite(ocrDist) && ocrDist > 0 ? `约 ${Math.round(ocrDist)}m` : ''
        const suspectTag = isWorldFallback
          ? '3D浮标兜底·玩家附近'
          : !isLoc ? '未精确定位' : (item as { boss_suspect?: unknown }).boss_suspect ? '临近Boss待复核' : '疑似待复核'
        const accentColor = isUnknownFlash ? '#f59e0b' : key === 'eggs' ? color('eggs') : '#fb923c'

        const tipBox = document.createElement('div')
        tipBox.className = 'map-discovery-tip-card'

        const tipHead = document.createElement('div')
        tipHead.className = 'map-discovery-tip-head'
        const tipTitle = document.createElement('div')
        tipTitle.className = 'map-discovery-tip-title'
        const tipDot = document.createElement('span')
        tipDot.className = 'map-discovery-tip-dot'
        tipDot.style.background = accentColor
        const tipTitleText = document.createElement('span')
        const displayKind = isRegionMerged ? `${kindText}（区域）` : kindText
        tipTitleText.textContent = isUnknownFlash ? kindText : isSuspected ? `疑似${displayKind}` : displayKind
        tipTitle.append(tipDot, tipTitleText)
        tipHead.append(tipTitle)

        const badgeText = isRegionMerged
          ? (isSuspected ? '区域合并·待复核' : regionSiteCount > 1 ? `区域合并 · ${regionSiteCount} 处` : '区域合并')
          : isSuspected ? suspectTag : siteCount > 1 ? `同站 ${siteCount} 条` : ''
        if (badgeText) {
          const badge = document.createElement('span')
          badge.className = 'map-discovery-tip-badge'
          badge.textContent = badgeText
          tipHead.append(badge)
        }
        tipBox.append(tipHead)

        if (speciesList.length) {
          const speciesRow = document.createElement('div')
          speciesRow.className = 'map-discovery-tip-species'
          const speciesLabel = document.createElement('span')
          speciesLabel.className = 'map-discovery-tip-species-label'
          speciesLabel.textContent = '可刷出'
          speciesRow.append(speciesLabel)
          speciesList.forEach((spName, idx) => {
            if (idx > 0) {
              const sep = document.createElement('span')
              sep.className = 'map-discovery-tip-species-label'
              sep.textContent = '·'
              speciesRow.append(sep)
            }
            const nameEl = document.createElement('span')
            nameEl.className = 'map-discovery-tip-kibo-name'
            nameEl.textContent = spName
            speciesRow.append(nameEl)
          })
          tipBox.append(speciesRow)
        } else if (isUnknownFlash) {
          const note = document.createElement('div')
          note.className = 'map-discovery-tip-note'
          note.textContent = '已检测到闪烁，暂未识别出蛋或特殊奇波'
          tipBox.append(note)
        }

        const metaGrid = document.createElement('div')
        metaGrid.className = 'map-discovery-tip-meta'
        const addMetaRow = (labelText: string, valueText: string, mono = false) => {
          const kEl = document.createElement('span')
          kEl.className = 'map-discovery-tip-key'
          kEl.textContent = labelText
          const vEl = document.createElement('span')
          vEl.className = mono ? 'map-discovery-tip-val map-discovery-tip-mono' : 'map-discovery-tip-val'
          vEl.textContent = valueText
          metaGrid.append(kEl, vEl)
        }
        addMetaRow(
          isUnknownFlash || isSuspected ? '估计坐标' : '坐标',
          isUnknownFlash || isSuspected
            ? `(~${pos[0].toFixed(0)}, ${pos[1].toFixed(0)})${bearingText ? ` · 方位 ${bearingText}` : ''}`
            : `(${pos[0].toFixed(1)}, ${pos[1].toFixed(1)})`,
          true,
        )
        if (distText) addMetaRow('3D浮标', distText)
        addMetaRow('观测', `${item.observations} 次${runTag ? ` · #${runTag.slice(0, 8)}` : ''}`)
        if (timeText) addMetaRow('时间', timeText, true)
        tipBox.append(metaGrid)

        const evId = item.evidence_image?.status === 'available' ? item.evidence_image.id : null
        const evRunId = item.evidence_run_id ?? item.run_id
        const evKind: 'egg' | 'special' = item.evidence_image_kind ?? (key === 'eggs' ? 'egg' : 'special')
        let imgSlot: HTMLDivElement | null = null
        let loadedEv = false
        if (evId && evRunId) {
          imgSlot = document.createElement('div')
          imgSlot.className = 'map-discovery-tip-media'
          const loadingText = document.createElement('span')
          loadingText.className = 'map-discovery-tip-media-status'
          loadingText.textContent = '加载小地图截图…'
          imgSlot.append(loadingText)
          tipBox.append(imgSlot)
        }
        const markerPx = isEggDiscovery ? (isRegionMerged ? 38 : 26) : (isRegionMerged ? 48 : 32)
        const halfPx = markerPx / 2
        const kindIconClass = isEggDiscovery ? 'map-discovery-icon-egg' : 'map-discovery-icon-special'
        const marker = L.marker(toLatLng(...pos), {
          pane: 'discoveriesPane',
          icon: L.divIcon({
            html: el,
            className: isSuspected || isUnknownFlash
              ? `map-discovery-icon ${kindIconClass} map-discovery-icon-suspected`
              : `map-discovery-icon ${kindIconClass}`,
            iconSize: [markerPx, markerPx],
            iconAnchor: [halfPx, halfPx],
          }),
        })
          .bindTooltip(tipBox, {
            direction: 'top',
            offset: [0, -halfPx],
            opacity: 0.98,
            className: 'map-discovery-tooltip',
          })
          .on('click', () => useUi.getState().selectDiscovery(`${key}:${item.group_id ?? item.ref}`))
        const setHovered = (hovered: boolean) => {
          marker.getElement()?.classList.toggle('is-hovered', hovered)
        }
        marker.on('mouseover', () => setHovered(true))
        marker.on('mouseout', () => setHovered(false))
        marker.on('tooltipopen', () => setHovered(true))
        marker.on('tooltipclose', () => setHovered(false))
        if (key === 'sightings' && !isUnknownFlash) {
          let activeTimer: number | null = null
          let avatarIdx = 0
          const showAvatarAt = (idx: number) => {
            if (!hoverAvatarEl || !baseImgEl || !portraitUrls.length) return
            hoverAvatarEl.src = portraitUrls[idx % portraitUrls.length]
            baseImgEl.style.opacity = '0'
            hoverAvatarEl.style.opacity = '1'
          }
          marker.on('mouseover', () => {
            if (!portraitUrls.length || !hoverAvatarEl || !baseImgEl) return
            avatarIdx = 0
            showAvatarAt(0)
            if (portraitUrls.length > 1 && activeTimer === null) {
              activeTimer = window.setInterval(() => {
                if (cancelledIcons || !hoverAvatarEl) return
                avatarIdx = (avatarIdx + 1) % portraitUrls.length
                hoverAvatarEl.style.opacity = '0'
                window.setTimeout(() => {
                  if (cancelledIcons || activeTimer === null || !hoverAvatarEl) return
                  hoverAvatarEl.src = portraitUrls[avatarIdx]
                  hoverAvatarEl.style.opacity = '1'
                }, 160)
              }, 1250)
              hoverTimers.push(activeTimer)
            }
          })
          marker.on('mouseout', () => {
            if (activeTimer !== null) {
              window.clearInterval(activeTimer)
              activeTimer = null
            }
            if (hoverAvatarEl) hoverAvatarEl.style.opacity = '0'
            if (baseImgEl) baseImgEl.style.opacity = '1'
          })
        }
        if (evId && evRunId && imgSlot) {
          const slot = imgSlot
          marker.on('tooltipopen', () => {
            if (loadedEv) return
            loadedEv = true
            void api.discoveryImage(geometry.id, evRunId, evKind, evId)
              .then((blob) => {
                if (cancelledIcons) return
                const url = URL.createObjectURL(blob)
                const img = document.createElement('img')
                img.src = url
                img.alt = `${kindText}小地图截图`
                img.className = 'map-discovery-tip-img'
                img.onload = () => {
                  URL.revokeObjectURL(url)
                  marker.getTooltip()?.update()
                }
                slot.replaceChildren(img)
              })
              .catch(() => {
                const errText = document.createElement('span')
                errText.className = 'map-discovery-tip-media-status'
                errText.textContent = '暂无可用截图'
                slot.replaceChildren(errText)
              })
          })
        }
        marker.addTo(g[key])
      }
    }
    // 候选弱信号（最低档置信度 >= 0.45）：淡色小圆点，默认图层关闭；跳过已存在正式/疑似发现 12m 内的重叠点
    const weakList = sightings.data?.weak_signals ?? []
    if (weakList.length && g.weakSignals) {
      const drawnPositions: [number, number][] = []
      for (const ds of [sightings.data, eggs.data]) {
        for (const item of ds?.groups ?? []) {
          const p = located(item) ? item.position : roughPosition(item)
          if (p) drawnPositions.push(p)
        }
      }
      const skipDist = 12 * upmPlan
      for (const ws of weakList) {
        const pos = ws.position
        if (!Array.isArray(pos) || pos.length !== 2) continue
        if (drawnPositions.some((dp) => Math.hypot(dp[0] - pos[0], dp[1] - pos[1]) <= skipDist)) continue
        const isEgg = ws.label === 'egg'
        const stroke = isEgg ? '#eab308' : '#a855f7'
        const pct = Math.round((ws.confidence ?? 0) * 100)
        const runPart = ws.run_id ? ` · 任务 #${ws.run_id.slice(0, 8)}` : ''
        L.circleMarker(toLatLng(pos[0], pos[1]), {
          radius: 4.5,
          color: stroke,
          weight: 1.5,
          opacity: 0.72,
          fillColor: stroke,
          fillOpacity: 0.25,
          dashArray: '2 2',
        })
          .bindTooltip(
            `弱信号（${isEgg ? '疑似蛋倾向' : '疑似特殊倾向'} · 置信度 ${pct}%）· 估计 (~${pos[0].toFixed(0)}, ${pos[1].toFixed(0)}) · ${ws.observations} 次${runPart}`,
            { direction: 'top', opacity: 0.92 },
          )
          .addTo(g.weakSignals)
      }
    }
    // 目录点位应可点击，不能被仅用于说明的航线宽线遮挡命中区域。
    for (const key of ['spawns', 'visited', 'tp'])
      g[key].eachLayer((layer) => {
        if (layer instanceof L.Path) layer.bringToFront()
      })
    return () => {
      cancelledIcons = true
      hoverTimers.forEach((id) => window.clearInterval(id))
    }
  }, [
    geometry,
    viewer.data?.coverage.radius_units,
    viewer.data?.report_coverage?.radius_units,
    viewer.data?.planned_routes,
    savedStore,
    viewer.data?.tp_profiles,
    viewer.data?.estimation_errors,
    active,
    activePlan,
    selected,
    quickScanOn,
    hoverRoute,
    colors,
    defs.data,
    sightings.data,
    refreshCycle,
    eggs.data,
    discoveryReviews.data,
    onPatrolPage,
    editing,
    recording,
    draftRoute,
    draftPaths,
    historic,
  ])

  // 低频轨迹增量只更新轨迹/扫掠；不重建目录、发现或计划图层。
  useEffect(() => {
    const g = groups.current
    if (!mapRef.current || !g.estimated) return
    const paths = editing || recording ? [] : trajectoryPaths
    const upm = geometry.units_per_meter || 3.2768
    const liveSweptRadius = active && !historic && activePlan?.coverage_radius_units ? activePlan.coverage_radius_units : 0
    const baseSweepRadius = sweep?.radius_units ?? (historic ? viewer.data?.report_coverage?.radius_units : 0) ?? 0
    // 实际覆盖：基础底带 + 每次 1/2/3 切人处 95m 半径圆形实际覆盖面积（画布异步并集，不阻塞飞控）
    const pulseRadiusUnits = 95 * upm
    const reportPulses = (viewer.data?.report_coverage?.scan_pulses ?? [])
      .map((p) => ({ x: p.x, y: p.y, radius: pulseRadiusUnits }))
    const livePulses = active && !historic
      ? (paths.length > 0 ? (activePlan?.scan_pulses ?? []).map((p) => ({ x: p.x, y: p.y, radius: pulseRadiusUnits })) : [])
      : reportPulses
    const radius = !historic
      ? (quickScanOn ? 78 * upm : 55 * upm)
      : (liveSweptRadius > 0 ? liveSweptRadius : (reportPulses.length > 0 ? Math.max(baseSweepRadius, 55 * upm) : baseSweepRadius))
    const specs: CoverageSpec[] = []
    for (const kind of ['estimated', 'input_track_fix'] as const) {
      const segments = paths.filter(segment => segment[0]?.kind === kind)
      if (radius > 0 && segments.length) specs.push({ id: `trajectory:${kind}`, layer: 'estCoverage',
        paths: segments, radius, pulses: kind === 'estimated' ? livePulses : undefined,
        color: colors.estCoverage ?? '#ff5964' })
    }
    if (!specs.some((s) => s.pulses && s.pulses.length > 0) && livePulses.length > 0) {
      specs.push({ id: 'trajectory:pulses', layer: 'estCoverage', paths: [], radius: pulseRadiusUnits,
        pulses: livePulses, color: colors.estCoverage ?? '#ff5964' })
    }
    coverageRef.current?.setTrajectory(specs)
    // 实际航线切人处打小红点（延迟/异步随图层刷新，不阻塞飞控）
    for (const dot of pulseDotLayers.current) g.estimated.removeLayer(dot)
    pulseDotLayers.current = editing || recording ? [] : livePulses.map((p) =>
      L.circleMarker(toLatLng(p.x, p.y), {
        radius: 2.5,
        stroke: false,
        fillColor: '#ef4444',
        fillOpacity: 0.95,
        pane: 'trajectoryPane',
      }).bindTooltip(tooltip('切人扫描点 · 95m 实际覆盖')).addTo(g.estimated),
    )
    const previous = trajectoryLayers.current
    const next: typeof previous = []
    for (const [index, segment] of paths.entries()) {
      const first = segment[0], line = segment.length > 1 && first.kind !== 'verified'
      const kind = `${first.kind}:${line ? 'line' : 'point'}`
      const color = first.kind === 'verified' ? '#4bd2ac' : colors.estimated ?? '#ff5964'
      const old = previous[index]
      let layer: L.Polyline | L.CircleMarker
      if (old?.kind === kind) {
        layer = old.layer
        if (old.points.length !== segment.length || old.points.some((p, i) => p.x !== segment[i].x || p.y !== segment[i].y)) {
          if (layer instanceof L.Polyline) layer.setLatLngs(segment.map(p => toLatLng(p.x, p.y)))
          else layer.setLatLng(toLatLng(first.x, first.y))
        }
        if (old.color !== color) layer.setStyle({ color })
      } else {
        if (old) g.estimated.removeLayer(old.layer)
        layer = line ? L.polyline(segment.map(p => toLatLng(p.x, p.y)), {
          color, weight: 2.5, opacity: .9, smoothFactor: 0, pane: 'trajectoryPane',
        }).bindTooltip(tooltip(first.kind === 'input_track_fix'
          ? '输入轨原生定位的显示形状；同源短缺口连接，扫掠仅为观测示意' : '融合估计的显示形状；保留原始观察点'))
          : L.circleMarker(toLatLng(first.x, first.y), { radius: first.kind === 'verified' ? 3 : 2,
            weight: 1, color, fillOpacity: .8, pane: 'trajectoryPane' })
        layer.addTo(g.estimated)
      }
      next.push({ layer, kind, points: segment, color })
    }
    for (const old of previous.slice(next.length)) g.estimated.removeLayer(old.layer)
    trajectoryLayers.current = next
  }, [trajectoryPaths, sweep?.radius_units, viewer.data?.report_coverage?.radius_units, viewer.data?.report_coverage?.scan_pulses, colors, historic, editing, recording, quickScanOn, active, activePlan?.coverage_radius_units, activePlan?.scan_pulses, geometry.units_per_meter])

  useEffect(() => {
    const group = groups.current.trajectoryRaw
    if (!group) return
    group.clearLayers()
    if (!layers.trajectoryRaw || editing || recording) return
    for (const point of trajectory)
      L.circleMarker(toLatLng(point.x, point.y), { radius: 2, weight: 0,
        fillColor: colors.trajectoryRaw ?? '#c084fc', fillOpacity: .65, interactive: false, pane: 'trajectoryPane' }).addTo(group)
  }, [trajectory, layers.trajectoryRaw, colors.trajectoryRaw, editing, recording])

  const selectedName = useUi((state) =>
    state.mapPoint?.kind === 'spawn' && state.mapPoint.mapId === geometry.id ? state.mapPoint.id : null,
  )
  const labeledSpawns = useMemo(
    () =>
      displaySpawns(geometry).map((p) => {
        const hab = habitatForSpawn(p, geometry)
        const spNames = hab ? [...new Set(hab.species.map((s) => s.name).filter(Boolean))] : []
        const cleanName = spNames.length
          ? spNames.join('·')
          : p.name && !p.name.startsWith('未知种类')
            ? p.name
            : '奇波点'
        return { ...p, name: cleanName }
      }),
    [geometry],
  )
  useEffect(() => {
    const names = groups.current.names as NameLabelLayer | undefined
    names?.setPoints(labeledSpawns)
    names?.setDisplay(layers.names ?? false, selectedName)
  }, [labeledSpawns, layers.names, selectedName])

  useEffect(() => {
    const map = mapRef.current
    const group = groups.current.edit
    if (!map || !group) return
    group.clearLayers()
    if (!editing || !draftRoute) return
    if (trackPreview?.route === draftRoute) {
      const { before, after } = trackPreview
      for(const p of before) L.circleMarker(toLatLng(p.x,p.y), {radius:2.2,stroke:false,fillColor:'#c084fc',fillOpacity:.75,interactive:false}).addTo(group)
      for(const path of after) L.polyline(path.map(p=>toLatLng(p.x,p.y)), { color:'#22d3ee', weight:3, dashArray:'6 5', interactive:false }).addTo(group)
    }
    const visible = draftRoute.input_track ? new Set(draftPaths?.flat()) : null
    const markers = draftPaths && isRecordedRoute(draftRoute) ? recordedMarkers(draftRoute, draftPaths) : null
    if (!isRecordedRoute(draftRoute)) {
      addSmoothEndMarkers(group, draftRoute)
    }
    for (const [index, p] of draftRoute.waypoints.entries()) {
      if (visible && !p.departure_ref && !visible.has(p)) continue
      const role = markers?.get(p)
      const isGather = (p.gather_seconds ?? 0) > 0
      const el = document.createElement('span')
      el.className = `map-waypoint ${isGather ? '!bg-emerald-600 !text-white ring-2 ring-emerald-300' : p.must_reach ? 'ring-2 ring-warning' : ''} ${selectedWaypoint === p.id ? 'map-waypoint-selected' : ''}`
      el.textContent = isGather ? '采' : String(index + 1)
      el.dataset.mapWaypointId = p.id
      const marker = L.marker(toLatLng(p.x, p.y), {
        draggable: mapEditing && !routeSaving && !p.departure_ref,
        bubblingMouseEvents: false,
        autoPan: true,
        icon: L.divIcon({ html: el, className: '', iconSize: [24, 24], iconAnchor: [12, 12] }),
      }).addTo(group)
      const hint = document.createElement('span')
      const action = draftRoute.actions_version === 1 ? null : altitudeAction(p)
      const explicitActions = p.actions?.map(actionDescription).join(' → ')
      const nextWp = draftRoute.waypoints[index + 1]
      const legacyTakeoff = draftRoute.actions_version !== 1 && Boolean(nextWp && !nextWp.ground_arrival && (index === 0 || p.ground_arrival))
      const legacyLand = draftRoute.actions_version !== 1 && Boolean(nextWp?.ground_arrival && !p.ground_arrival) ? (nextWp.landing_seconds ?? 0) : null
      const gatherBadge = isGather ? `采集${p.gather_item ? `·${p.gather_item}` : ''} ${p.gather_seconds}s` : undefined
      addAltitudeBadges(
        el,
        action,
        draftRoute.actions_version === 1 ? p.actions : undefined,
        { takeoff: legacyTakeoff, landSeconds: legacyLand, gatherLabel: gatherBadge, sprint: Boolean(p.sprint_intervals?.length) },
      )
      const gatherHint = isGather ? ` · 采集${p.gather_item ? `·${p.gather_item}` : ''} ${p.gather_seconds}s` : ''
      hint.textContent = `${index + 1} · ${p.name || '航点'} · ${role ? `${role} · ` : ''}${p.ground_arrival ? '陆行' : '飞行'}${p.must_reach ? ' · 必达' : ''}${gatherHint}${explicitActions ? ` · ${explicitActions}` : action ? ` · ${action.description}` : ''}`
      marker.bindTooltip(hint)
      marker.on('click', event => { consumeMapEvent(event); useRouteDraft.getState().select(p.id) })
      const element = marker.getElement()
      if (element) {
        element.setAttribute('aria-label', `航点 ${index + 1} · ${p.name || '未命名航点'}`)
        if (action) element.setAttribute('aria-description', action.description)
        const unbindKeys = bindLandmarkKeys(element, () => useRouteDraft.getState().select(p.id))
        marker.on('remove', unbindKeys)
      }

      marker.on('dragend', () => {
        const state = useRouteDraft.getState(), snapshot = useEngine.getState().snapshot
        const position = marker.getLatLng()
        // 预览回执前恢复源点；失败不把局部图标留在未被接受的位置。
        marker.setLatLng(toLatLng(p.x, p.y))
        if (!state.mapEditing || state.saving || isTaskActive(snapshot) || snapshot.recording_active || state.route !== draftRoute) return
        state.select(p.id)
        setEditError('')
        if (!draftRoute.input_track) { state.movePoint(p.id, { x: position.lng, y: position.lat }); return }
        try {
          const candidate = moveRecordedPoint(draftRoute, p.id, { x: position.lng, y: position.lat }, draftRoute.recorded_edit?.source_digest ?? '')
          void deriveRequest.current({ route: draftRoute, candidate }).catch(error => setEditError(error instanceof Error ? error.message : '拖点预览失败，原草稿已保留。'))
        } catch (error) { setEditError(error instanceof Error ? error.message : '拖点无效，原草稿已保留。') }
      })
    }
    let hint: L.Marker | null = null
    const project = (event: L.LeafletMouseEvent) => {
      const route = useRouteDraft.getState().route
      const scale = map.project(toLatLng(1, 0)).distanceTo(map.project(toLatLng(0, 0)))
      return route && scale > 0
        ? nearestRouteSegment(route.waypoints, { x: event.latlng.lng, y: event.latlng.lat }, 12 / scale)
        : null
    }
    const move = (event: L.LeafletMouseEvent) => {
      if (!mapEditing || routeSaving || isRecordedRoute(draftRoute)) return
      const hit = project(event)
      if (!hit) {
        hint?.remove()
        hint = null
        return
      }
      if (hint) hint.setLatLng(toLatLng(hit.point.x, hit.point.y))
      else {
        const label = document.createElement('span')
        label.className = 'map-waypoint ring-2 ring-primary'
        label.textContent = '+'
        hint = L.marker(toLatLng(hit.point.x, hit.point.y), {
          interactive: false,
          icon: L.divIcon({ html: label, className: '', iconSize: [24, 24], iconAnchor: [12, 12] }),
        }).addTo(group)
      }
    }
    const leave = () => {
      hint?.remove()
      hint = null
    }
    const click = (event: L.LeafletMouseEvent) => {
      const state = useRouteDraft.getState(), snapshot = useEngine.getState().snapshot
      if (!state.mapEditing || state.saving || routeSaving || isTaskActive(snapshot) || snapshot.recording_active ||
          !state.route || isRecordedRoute(state.route)) return
      const original = event.originalEvent
      const target = original?.target
      // 目录点、航点、诊断 marker 都消费命中，不能传播成空白加点。
      if ((original && consumedMapEvents.has(original)) ||
          (target instanceof Element && target.closest('.leaflet-marker-icon,.leaflet-control'))) return
      const hit = project(event)
      if (hit) state.insertPoint(hit.point, false, hit.index + 1)
      else state.insertPoint({ x: event.latlng.lng, y: event.latlng.lat })
    }
    map.on('click', click)
    map.on('mousemove', move)
    map.on('mouseout', leave)
    return () => {
      leave()
      map.off('click', click)
      map.off('mousemove', move)
      map.off('mouseout', leave)
    }
  }, [editing, draftRoute, draftPaths, trackPreview, selectedWaypoint, mapEditing, routeSaving])

  useEffect(() => {
    const group = groups.current.routeIssues
    if (!group) return
    group.clearLayers()
    if (
      !editing ||
      !draftRoute ||
      !validation ||
      validation.mapId !== geometry.id ||
      validation.revision !== geometry.revision
    )
      return
    const color = window.getComputedStyle(document.documentElement).getPropertyValue('--destructive').trim()
    const connected = draftPaths && isRecordedRoute(draftRoute)
      ? new Map(draftPaths.flatMap(path => path.slice(1).map((p, i) => [p, path[i]] as const))) : null
    for (const issue of validation.issues) {
      const index = issue.segment_index
      if (index === undefined) continue
      const a = draftRoute.waypoints[index],
        b = draftRoute.waypoints[index + 1]
      if (!a || !b || ![a.x, a.y, b.x, b.y].every(Number.isFinite)) continue
      const hasLeg = !connected || connected.get(b) === a
      if (hasLeg) L.polyline([toLatLng(a.x, a.y), toLatLng(b.x, b.y)], {
        color,
        weight: 6,
        dashArray: '8 4',
        interactive: false,
      }).addTo(group)
      const label = document.createElement('span')
      label.className =
        'grid size-5 place-items-center rounded-full bg-destructive text-xs font-bold text-white shadow-md'
      label.textContent = '!'
      label.dataset.routeIssueCode = issue.code
      const marker = L.marker(hasLeg ? toLatLng((a.x + b.x) / 2, (a.y + b.y) / 2) : toLatLng(b.x, b.y), {
        icon: L.divIcon({ html: label, className: '', iconSize: [20, 20], iconAnchor: [10, 10] }),
      })
        .bindTooltip(tooltip(issue.message))
        .on('click', () => useRouteDraft.getState().select(b.id))
        .addTo(group)
      const element = marker.getElement()
      if (element) {
        element.setAttribute('aria-label', `异常航段 ${index + 1}`)
        const unbind = bindLandmarkKeys(element, () => useRouteDraft.getState().select(b.id))
        marker.on('remove', unbind)
      }
    }
  }, [editing, draftRoute, draftPaths, validation, geometry.id, geometry.revision])

  // 暂停/短暂丢点和重新开启跟随不算新运行，保留用户缩放。
  useEffect(() => {
    if (!snapshot.running || historic || followedRun.current === runGeneration) return
    followedRun.current = runGeneration
    followZoomSet.current = false
    useUi.getState().setFollowPlayer(true)
  }, [snapshot.running, historic, runGeneration])

  // 巡航启动后同步关闭前端常驻扫描与自动刷新开关（后端启动时已持久化关闭，保留常驻覆盖半径偏好）
  useEffect(() => {
    if (!active) return
    const st = useUi.getState()
    if (st.persistentScan || st.persistentAutoRefresh) {
      useUi.setState({ persistentScan: false, persistentAutoRefresh: false })
    }
  }, [active])

  // 开启常驻扫描或切换到 90m 覆盖时重新计算合适缩放比例，避免 90m 覆盖圈显得过大
  useEffect(() => {
    if (persistentScan) {
      followZoomSet.current = false
    }
  }, [persistentScan, persistentCoverage])

  useEffect(() => {
    const upm = geometry.units_per_meter || 3.2768
    const liveTrail = manualObservation.scanTrail
    const savedTrail = viewer.data?.persistent_scan_trail ?? []
    const trail = liveTrail.length ? liveTrail : savedTrail
    if (!persistentScan || persistentCoverage === 'off' || historic || editing || recording || !trail.length) {
      coverageRef.current?.setPersistent([])
      return
    }
    const radius = (persistentCoverage === '90m' ? 90 : 60) * upm
    const pts = trail.map(([tx, ty]) => ({ x: tx, y: ty }))
    const spec: CoverageSpec = pts.length >= 2
      ? { id: 'persistent:coverage', layer: 'persistentCoverage', paths: [pts], radius, color: '#22c55e' }
      : { id: 'persistent:coverage', layer: 'persistentCoverage', paths: [], radius, pulses: [{ x: pts[0].x, y: pts[0].y, radius }], color: '#22c55e' }
    coverageRef.current?.setPersistent([spec])
  }, [manualObservation.scanTrail, viewer.data?.persistent_scan_trail, persistentScan, persistentCoverage, geometry.units_per_meter, historic, editing, recording])
  const manual = !historic && !recording && !active && !snapshot.recording_active ? manualObservation.current : null
  const inputTrack = 'input_track_pose' in snapshot
  const rawPose = activePlan && !historic && !editing && !recording &&
    (!inputTrack || samePatrol(activePlan, snapshot.input_track_pose))
    ? playerPose(snapshot, { mapId: geometry.id, mapName: geometry.name, taskMap: activePlan.map_id }) : null
  const patrolPose = !inputTrack ? rawPose : rawPose && activePlan && trackDisplay && samePatrol(activePlan, trackDisplay)
    ? { ...rawPose, x: trackDisplay.x, y: trackDisplay.y } : null
  // 手动观察仅绕过任务/编辑入口；巡航计划、输入轨和运行状态的原门限保持原义。
  const pose = manual ? { ...manual, headingConfirmed: manual.heading !== null } : patrolPose
  const x = pose?.x ?? null, y = pose?.y ?? null, heading = pose?.heading ?? null
  const headingConfirmed = pose?.headingConfirmed ?? false
  const poseToken = manual ? `${manual.observation_id}:${manual.frame_seq}` : inputTrack ? trackDisplay?.token : null
  const poseScope = manual ? JSON.stringify([manual.map_id, manual.observation_id]) : JSON.stringify([runGeneration, activePlan?.run_id, activePlan?.map_id, activePlan?.route_id,
    trackDisplay?.pose_token, inputTrack ? 'input_track_sift' : 'estimated'])
  const playerLabel = manual ? `当前位置实测${heading === null ? '；无同帧朝向' : ''}` : inputTrack && snapshot.input_track_pose
    ? `输入轨小地图实测（显示短窗）；定位误差 ${snapshot.input_track_pose.uncertainty_world.toFixed(1)} 世界单位${heading === null ? '；无同帧朝向' : ''}`
    : headingConfirmed
      ? '引擎估计位置（仅供参考）'
      : heading === null
        ? '引擎估计位置；角色朝向未确认'
        : '引擎估计位置；箭头为镜头先验，角色朝向未确认'

  useEffect(() => {
    const map = mapRef.current, group = groups.current.player
    if (!map || !group) return
    if (x === null || y === null) {
      if (playerRef.current) group.removeLayer(playerRef.current)
      followPan.current = null
      return
    }
    // Marker 与内部图标复用；只有点/箭头切换才改 SVG，朝向更新不替换 DOM。
    const dot = heading === null
    if (!playerIcon.current) {
      const element = document.createElement('span')
      element.className = 'map-player'
      element.style.display = 'inline-block'
      element.style.transformOrigin = '50% 50%'
      element.style.filter = 'drop-shadow(0 0 2px rgba(0,0,0,.8))'
      playerIcon.current = { element, dot: !dot, heading: null, confirmed: !headingConfirmed }
    }
    const icon = playerIcon.current
    if (icon.dot !== dot) {
      icon.element.innerHTML = dot
        ? '<svg viewBox="0 0 24 24" width="26" height="26"><circle cx="12" cy="12" r="5" fill="#f59e0b" stroke="#0b0f14" stroke-width="1.4"/></svg>'
        : '<svg viewBox="0 0 24 24" width="26" height="26"><path d="M12 2 L19 21 L12 16.5 L5 21 Z" fill="#f59e0b" stroke="#0b0f14" stroke-width="1.4" stroke-linejoin="round"/></svg>'
      icon.dot = dot
    }
    if (icon.heading !== heading) {
      icon.element.style.transform = dot ? '' : `rotate(${headingRotation(heading!)}deg)`
      icon.heading = heading
    }
    if (icon.confirmed !== headingConfirmed) {
      icon.element.style.opacity = headingConfirmed ? '1' : '0.65'
      icon.confirmed = headingConfirmed
    }
    const target = L.latLng(toLatLng(x, y))
    if (!playerRef.current) {
      playerRef.current = L.marker(target, {
        icon: L.divIcon({ html: icon.element, className: '', iconSize: [28, 28], iconAnchor: [14, 14] }),
      }).bindTooltip(playerLabel)
    }
    const marker = playerRef.current
    if (!marker.getLatLng().equals(target, 0)) marker.setLatLng(target)
    if (marker.getTooltip()?.getContent() !== playerLabel) marker.setTooltipContent(playerLabel)
    if (!group.hasLayer(marker)) marker.addTo(group)
    if (!followPlayer || !viewportReady) { followPan.current = null; return }
    // 首次跟随定级，之后失焦/丢点/暂停恢复均尊重用户缩放；常驻 90m 覆盖与快扫宽走廊适当拉远视口。
    if (!followZoomSet.current) {
      followZoomSet.current = true
      const size = map.getSize()
      const wide90m = persistentScan && persistentCoverage === '90m'
      const wide60m = persistentScan && persistentCoverage === '60m'
      const denom = (wide90m ? 340 : (quickScanOn || wide60m) ? 245 : 150) * tile
      const wantZoom = Math.log2(Math.min(size.x * W, size.y * H) / denom)
      const maxAutoZoom = wide90m ? 2 : (quickScanOn || wide60m) ? 3 : 4
      map.setView(target, Math.max(0, Math.min(maxAutoZoom, Math.round(wantZoom))), { animate: false })
      followPan.current = { at: performance.now(), target }
      return
    }
    const px = map.latLngToContainerPoint(target), size = map.getSize()
    const drift = Math.hypot(px.x - size.x / 2, px.y - size.y / 2)
    const now = performance.now()
    // 即时平移不与下一条120ms快照争抢动画；400ms限频加18%死区。
    if (drift > Math.min(size.x, size.y) * .18 && (!followPan.current || now - followPan.current.at >= 400)) {
      map.panTo(target, { animate: false })
      followPan.current = { at: now, target }
    }
  }, [x, y, heading, headingConfirmed, playerLabel, poseToken, poseScope, followPlayer, viewportReady, W, H, tile, persistentScan, persistentCoverage, quickScanOn])
  const baseFailed = baseState === 'failed' || (!tiles?.available &&
    (tilesError || tiles?.state === 'failed' || tiles?.state === 'cancelled' || tiles?.state === 'changed'))
  const baseMessage = baseState === 'ready' ? null : tiles?.state === 'unavailable' ? '此地图尚无底图'
    : baseFailed ? '底图未能加载，可在地图管理中重新扫描' : '正在加载底图…'
  return (
    <div className="relative h-full w-full">
      <div ref={el} className="h-full w-full" />
      {viewportReady && recording && <RecordingOverlay mapRef={mapRef} mid={geometry.id} />}
      {editing && draftRoute && trackPreview?.route === draftRoute && (
        <p aria-label="地图对比图例" className="pointer-events-none absolute bottom-16 left-3 z-[500] rounded-lg border bg-card px-3 py-2 text-xs">
          <strong>{draftRoute.input_track ? '去锯齿对比' : '精简对比'}</strong> · 计划线：{draftDirty ? '未保存草稿' : '已保存'}<br />
          <span aria-hidden="true" className="mr-1 inline-block size-2 rounded-full bg-[#c084fc]" />{draftRoute.input_track ? '原始定位' : '原航点'}
          <span aria-hidden="true" className="mx-1 inline-block w-5 align-middle border-t-2 border-dashed border-[#22d3ee]" />候选形状
        </p>
      )}
      {editing && editError && <p role="alert" className="absolute bottom-20 left-3 z-[500] max-w-sm rounded-lg border bg-card px-3 py-2 text-xs text-destructive">{editError}</p>}
      {baseMessage && (
        <p role="status" className="pointer-events-none absolute bottom-4 left-4 z-[500] rounded-lg border bg-card px-3 py-2 text-xs text-muted-foreground">
          {baseMessage}
        </p>
      )}
    </div>
  )
}
