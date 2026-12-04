import type { AppearanceSettings, MapPointDetails, Route, RouteDocument, UiPreferences } from '@/lib/types'
import { isTaskActive } from '@/lib/patrol-state'
import { useEngine } from './engine'
import {
  cleanProfiles,
  mapViewFor,
  migrateLayers,
  resolveLayers,
  type LayerProfiles,
  type MapViewPage,
} from '@/lib/layer-profiles'
import { confirmAllRouteLeave, useRouteDraft } from './routeDraft'
import { create } from 'zustand'
import { persist } from 'zustand/middleware'

/* 信息架构（见 docs/frontend/DESIGN.md §2）：
 *   巡航 / 发现 / 航线 / 记录 —— 共用同一张常驻地图，右侧换任务面板；
 *   设置/外观 —— 独立整页覆盖（任务参数/纯UI偏好）。
 * 图层不再是导航项，而是地图右上角的浮层。 */
export type Page = 'patrol' | 'discoveries' | 'gathering' | 'routes' | 'routehub' | 'terrain3d' | 'history' | 'settings' | 'appearance'
export const MAP_PAGES: Page[] = ['patrol', 'discoveries', 'gathering', 'routes', 'history']

export type Theme = AppearanceSettings['theme']

export type RouteHubIntent =
  | {
      action: 'upload'
      mapId: string
      route: Route
      document: RouteDocument
      filename: string
    }
  | {
      action: 'upload_diag'
      filename: string
      bytes: ArrayBuffer
      title: string
      description: string
      category: string
    }
  | null

interface UiState {
  page: Page
  routeMode: 'edit' | 'record'
  setRouteMode: (mode: 'edit' | 'record', automatic?: boolean) => void
  routeModeTouched: boolean
  mapTouched: boolean
  recordingGuide: boolean
  setRecordingGuide: (open: boolean) => void
  routeHubIntent: RouteHubIntent
  setRouteHubIntent: (intent: RouteHubIntent) => void
  persistentCoordinates: boolean
  persistentScan: boolean
  persistentAutoRefresh: boolean
  persistentCoverage: 'off' | '60m' | '90m'
  setPersistentCoverage: (mode: 'off' | '60m' | '90m') => void
  lastRoutes: UiPreferences['last_routes']
  preferencesReady: boolean
  applyPreferences: (preferences: UiPreferences) => void
  settingsSection: string
  experimentalUnlocked: boolean
  setExperimentalUnlocked: (enabled: boolean) => void
  showTerrain3D: boolean
  setShowTerrain3D: (enabled: boolean) => void
  panelOpen: boolean
  /** 左侧导航收起为图标轨（DESIGN.md §3） */
  navCollapsed: boolean
  toggleNav: () => void
  theme: Theme
  palette: AppearanceSettings['palette']
  reducedMotion: boolean
  applyAppearance: (settings: AppearanceSettings) => void
  mapId: string
  portraitSpecies: Record<string, string[]>
  setPortraitSpecies: (mapId: string, species: string[]) => void
  hiddenCollectibles: Record<string, string[]>
  setHiddenCollectibles: (mapId: string, names: string[]) => void
  collectibleIcons: Record<string, string[]>
  setCollectibleIcons: (mapId: string, names: string[]) => void
  runId: string | null
  /** 图层开关；初值由 /api/layers 的 default 填充（见 MapView） */
  layers: Record<string, boolean>
  layerProfiles: LayerProfiles
  layerProfilePage: MapViewPage
  layerDefaults: Record<string, boolean>
  resetPageLayers: () => void
  /** 面板里悬停的航线，地图上高亮 */
  hoverRoute: string | null
  mapPoint: MapPointDetails | null
  mapSearchOpen: boolean
  setMapSearchOpen: (open: boolean) => void
  /** 巡航时地图自动跟随玩家（拖动地图会临时关闭，点跟随按钮恢复） */
  followPlayer: boolean
  setFollowPlayer: (v: boolean) => void
  selectMapPoint: (point: MapPointDetails | null) => void
  discoverySelection: string | null
  selectDiscovery: (key: string | null) => Promise<void>
  setPage: (p: Page) => Promise<void>
  setSettingsSection: (s: string) => void
  setPanelOpen: (v: boolean) => void
  setTheme: (t: Theme) => void
  setMapId: (id: string) => Promise<void>
  setRunId: (id: string | null) => void
  setLayer: (key: string, on: boolean) => void
  initLayers: (defaults: Record<string, boolean>) => void
  setHoverRoute: (id: string | null) => void
}

export const useUi = create<UiState>()(
  persist(
    (set, get) => ({
      page: 'patrol',
      routeMode: 'edit',
      routeModeTouched: false,
      mapTouched: false,
      setRouteMode: (routeMode, automatic = false) => {
        if (!useRouteDraft.getState().switchWorkspace(routeMode)) return
        set({ routeMode, recordingGuide: false, ...(!automatic ? { routeModeTouched: true } : {}) })
      },
      recordingGuide: false,
      setRecordingGuide: recordingGuide => {
        if (!recordingGuide || (!useRouteDraft.getState().saving && !isTaskActive(useEngine.getState().snapshot))) set({ recordingGuide })
      },
      routeHubIntent: null,
      setRouteHubIntent: routeHubIntent => set({ routeHubIntent }),
      persistentCoordinates: false,
      persistentScan: false,
      persistentAutoRefresh: false,
      persistentCoverage: '60m',
      setPersistentCoverage: persistentCoverage => set({ persistentCoverage }),
      lastRoutes: {},
      preferencesReady: false,
      applyPreferences: preferences => {
        const state = get()
        const canRestoreMap = !state.preferencesReady && !state.mapTouched && !useRouteDraft.getState().anyDirty() &&
          !isTaskActive(useEngine.getState().snapshot) && !useEngine.getState().snapshot.recording_active
        if (canRestoreMap && preferences.last_map_id && preferences.last_map_id !== state.mapId) useRouteDraft.getState().clearAll()
        const cov = preferences.persistent_coverage
        const validCov = cov === 'off' || cov === '60m' || cov === '90m' ? cov : state.persistentCoverage
        set({ preferencesReady: true, persistentCoordinates: preferences.persistent_coordinates === true,
          persistentScan: preferences.persistent_scan === true,
          persistentAutoRefresh: preferences.persistent_auto_refresh === true,
          persistentCoverage: validCov,
          lastRoutes: preferences.last_routes ?? {},
          ...(canRestoreMap && preferences.last_map_id ? { mapId: preferences.last_map_id } : {}) })
      },
      settingsSection: 'base',
      experimentalUnlocked: false,
      setExperimentalUnlocked: (experimentalUnlocked) => set((state) => ({
        experimentalUnlocked,
        settingsSection: !experimentalUnlocked && state.settingsSection === 'experimental' ? 'about' : state.settingsSection,
      })),
      showTerrain3D: false,
      setShowTerrain3D: (showTerrain3D) => set((state) => ({
        showTerrain3D,
        page: !showTerrain3D && state.page === 'terrain3d' ? 'patrol' : state.page,
      })),
      panelOpen: true,
      navCollapsed: false,
      toggleNav: () => set((s) => ({ navCollapsed: !s.navCollapsed })),
      theme: 'light',
      palette: 'sprout',
      reducedMotion: false,
      applyAppearance: (settings) =>
        set({ theme: settings.theme, palette: settings.palette, reducedMotion: settings.reduced_motion }),
      mapId: 'sprout_valley',
      portraitSpecies: {},
      setPortraitSpecies: (mapId, species) => set((state) => ({
        portraitSpecies: { ...state.portraitSpecies, [mapId]: [...new Set(species)] },
      })),
      hiddenCollectibles: {},
      setHiddenCollectibles: (mapId, names) => set((state) => ({
        hiddenCollectibles: { ...state.hiddenCollectibles, [mapId]: [...new Set(names)] },
      })),
      collectibleIcons: {},
      setCollectibleIcons: (mapId, names) => set((state) => ({
        collectibleIcons: { ...state.collectibleIcons, [mapId]: [...new Set(names)] },
      })),
      runId: null,
      layers: resolveLayers('patrol'),
      layerProfiles: {},
      layerProfilePage: 'patrol',
      layerDefaults: {},
      followPlayer: true,
      setFollowPlayer: (followPlayer) => set({ followPlayer }),
      hoverRoute: null,
      mapPoint: null,
      mapSearchOpen: false,
      setMapSearchOpen: (mapSearchOpen) => set({ mapSearchOpen }),
      selectMapPoint: (mapPoint) => set({ mapPoint, mapSearchOpen: Boolean(mapPoint) }),
      discoverySelection: null,
      selectDiscovery: async (discoverySelection) => {
        if (useRouteDraft.getState().saving) return
        const state = get()
        set({
          discoverySelection,
          page: 'discoveries',
          panelOpen: true,
          layerProfilePage: 'discoveries',
          layers: resolveLayers('discoveries', state.layerDefaults, state.layerProfiles.discoveries),
        })
      },
      setPage: async (page) => {
        if (!useRouteDraft.getState().saving) {
          const state = get()
          const layerProfilePage = mapViewFor(page, state.layerProfilePage)
          set({
            page,
            panelOpen: true,
            layerProfilePage,
            layers: resolveLayers(layerProfilePage, state.layerDefaults, state.layerProfiles[layerProfilePage]),
          })
        }
      },
      setSettingsSection: (settingsSection) => set({ settingsSection }),
      setPanelOpen: (panelOpen) => set({ panelOpen }),
      setTheme: (theme) => set({ theme }),
      setMapId: async mapId => {
        if (mapId === get().mapId) return
        if (isTaskActive(useEngine.getState().snapshot) || useEngine.getState().snapshot.recording_active) return
        if (await confirmAllRouteLeave())
          set({ mapId, runId: null, mapPoint: null, mapSearchOpen: false, discoverySelection: null, recordingGuide: false })
      },
      setRunId: (runId) => set({ runId }),
      setLayer: (key, on) =>
        set((state) => {
          const page = state.layerProfilePage
          const profile = { ...state.layerProfiles[page], [key]: on }
          return {
            layerProfiles: { ...state.layerProfiles, [page]: profile },
            layers: resolveLayers(page, state.layerDefaults, profile),
          }
        }),
      initLayers: (defaults) =>
        set((state) => ({
          layerDefaults: defaults,
          layers: resolveLayers(state.layerProfilePage, defaults, state.layerProfiles[state.layerProfilePage]),
        })),
      resetPageLayers: () =>
        set((state) => ({
          layerProfiles: { ...state.layerProfiles, [state.layerProfilePage]: {} },
          layers: resolveLayers(state.layerProfilePage, state.layerDefaults),
        })),
      setHoverRoute: (hoverRoute) => set({ hoverRoute }),
    }),
    {
      name: 'kibo.ui.v2',
      version: 1,
      migrate: (value) => migrateLayers(value),
      merge: (persisted, current) => {
        const saved = migrateLayers(persisted) as Partial<UiState>
        const showTerrain3D = saved.showTerrain3D === true
        const safePage = saved.page === 'terrain3d' && !showTerrain3D ? 'patrol' : saved.page
        const layerProfilePage = mapViewFor(safePage, saved.layerProfilePage)
        const layerProfiles = cleanProfiles(saved.layerProfiles)
        return {
          ...current,
          ...saved,
          page: safePage ?? current.page,
          showTerrain3D,
          experimentalUnlocked: false,
          routeModeTouched: false,
          mapTouched: false,
          mapId: current.mapId,
          layerProfiles,
          layerProfilePage,
          layers: resolveLayers(layerProfilePage, current.layerDefaults, layerProfiles[layerProfilePage]),
        }
      },
      partialize: (s) => ({
        page: s.page,
        navCollapsed: s.navCollapsed,
        showTerrain3D: s.showTerrain3D,
        theme: s.theme,
        palette: s.palette,
        reducedMotion: s.reducedMotion,
        layerProfiles: s.layerProfiles,
        layerProfilePage: s.layerProfilePage,
      }),
    },
  ),
)
