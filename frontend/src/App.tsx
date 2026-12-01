import { Component, type CSSProperties, type ReactNode, lazy, Suspense } from 'react'
import { PanelRightOpen } from 'lucide-react'
import { DesktopTitleBar } from '@/components/shell/DesktopTitleBar'
import { Rail } from '@/components/shell/Rail'
import { Button } from '@/components/ui/button'
import { DialogHost } from '@/components/ui/dialog'
import { DiscoveriesPanel } from '@/features/discoveries/DiscoveriesPanel'
import { GatheringPanel } from '@/features/gathering/GatheringPanel'
import { HistoryPanel } from '@/features/history/HistoryPanel'
import { CoordinatesPreference, MapOverlay } from '@/features/map/MapOverlay'
import { pill } from '@/features/map/overlay-style'
import { PatrolPanel } from '@/features/patrol/PatrolPanel'
import { RoutesPanel } from '@/features/routes/RoutesPanel'
import { useAppearanceSync, useUiPreferencesSync } from '@/lib/useAppearance'
import { useEngineStream } from '@/lib/useEngineStream'
import { useDesktopCloseGuard } from '@/lib/useDesktopCloseGuard'
import { cn } from '@/lib/utils'
import { MAP_PAGES, type Page, useUi } from '@/stores/ui'

/* 布局（DESIGN.md §3）：导航轨 72px | 常驻地图（flex-1）| 任务面板 400px。
 * 设置页整页覆盖在地图之上；地图只隐藏不卸载，返回时不必重建 Leaflet、重拉瓦片。 */

const MapView = lazy(() => import('@/features/map/MapView').then((module) => ({ default: module.MapView })))
const Terrain3DPage = lazy(() => import('@/features/terrain/Terrain3DPage').then((module) => ({ default: module.Terrain3DPage })))
const RouteHubPage = lazy(() => import('@/features/routes/RouteHubPage').then((module) => ({ default: module.RouteHubPage })))
const SettingsPage = lazy(() => import('@/features/settings/SettingsPage').then((module) => ({ default: module.SettingsPage })))
const AppearancePage = lazy(() => import('@/features/settings/AppearancePage').then((module) => ({ default: module.AppearancePage })))

// 边界仅包住非首屏整页；加载失败仍可回巡航暂停/停止，全局停止始终在 Rail。
class DeferredPageBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  render() {
    if (this.state.failed) return (
      <div role="alert" className="flex h-full flex-col items-center justify-center gap-3 p-6 text-sm">
        <p>页面模块加载失败，请停止任务后刷新页面重试。</p>
        <p className="text-xs text-muted-foreground">可返回巡航暂停或停止，也可使用侧栏的全局停止。</p>
        <Button variant="outline" onClick={() => void useUi.getState().setPage('patrol')}>返回巡航</Button>
      </div>
    )
    return this.props.children
  }
}

function TaskPanel({ page }: { page: Page }) {
  switch (page) {
    case 'patrol':
      return <PatrolPanel />
    case 'discoveries':
      return <DiscoveriesPanel />
    case 'gathering':
      return <GatheringPanel />
    case 'routes':
      return <RoutesPanel />
    case 'history':
      return <HistoryPanel />
    default:
      return null
  }
}

export default function App() {
  useEngineStream()
  useDesktopCloseGuard()
  useAppearanceSync()
  useUiPreferencesSync()
  const { page, panelOpen, setPanelOpen, navCollapsed } = useUi()
  const onMap = MAP_PAGES.includes(page)

  return (
    <div
      className="flex h-full flex-col overflow-hidden bg-chrome"
      // 侧栏宽度供运行诊断抽屉等 fixed 元素对齐（RuntimeTools）
      style={{ '--nav-w': navCollapsed ? '64px' : '220px' } as CSSProperties}
    >
      <DialogHost />
      <DesktopTitleBar />
      <div className="flex min-h-0 flex-1 overflow-hidden">
        <Rail />
        {/* 内容卡：灰色外框里的白色圆角面，地图、任务面板和整页设置都在卡内裁切 */}
        <div className="relative my-2 mr-2 flex min-w-0 flex-1 overflow-hidden rounded-2xl border bg-background shadow-sm">
          <section className={cn('relative min-w-0 flex-1', !onMap && 'invisible')}>
            <div className="absolute inset-0">
              <Suspense
                fallback={
                  <div className="grid h-full place-items-center text-sm text-muted-foreground">加载地图模块…</div>
                }
              >
                <MapView />
              </Suspense>
            </div>
            <MapOverlay />
            {!panelOpen && (
              <Button
                data-map-name-occluder
                variant="ghost"
                className={cn('absolute top-3 right-14 z-[500] h-10 gap-2 px-3.5 text-xs font-medium shadow-sm', pill)}
                onClick={() => setPanelOpen(true)}
              >
                <PanelRightOpen className="size-4 text-primary" />
                {{ patrol: '展开巡航', routes: '展开线路', discoveries: '展开发现', gathering: '展开采集', history: '展开记录' }[page as 'patrol' | 'routes' | 'discoveries' | 'gathering' | 'history'] ?? '展开面板'}
              </Button>
            )}
          </section>
          <aside
            className={cn(
              'shrink-0 overflow-hidden border-l bg-background transition-[width] duration-200',
              onMap && panelOpen ? 'w-[400px]' : 'w-0 border-l-0',
            )}
          >
            <div className="flex h-full w-[400px] flex-col">
              <div className="min-h-0 flex-1"><TaskPanel page={page} /></div>
              {(page === 'routes' || page === 'patrol') && <CoordinatesPreference />}
            </div>
          </aside>
          {(page === 'settings' || page === 'appearance' || page === 'terrain3d' || page === 'routehub') && (
            <div className="absolute inset-0 z-[600] bg-background">
              <DeferredPageBoundary key={page}>
                <Suspense fallback={<div role="status" className="grid h-full place-items-center text-sm text-muted-foreground">加载页面…</div>}>
                  {page === 'appearance' ? <AppearancePage /> : page === 'terrain3d' ? <Terrain3DPage /> : page === 'routehub' ? <RouteHubPage /> : <SettingsPage />}
                </Suspense>
              </DeferredPageBoundary>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
