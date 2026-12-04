import { LAYER_GROUPS, PAGE_TITLES } from '@/lib/layer-profiles'
import { ChevronDown, ChevronRight, Layers, LocateFixed, Maximize, Minus, Plus } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Select } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { Segmented } from '@/components/ui/segmented'
import { Tip } from '@/components/ui/tooltip'
import {
  useMapPending,
  useConfigItem,
  useConfigPending,
  useConfigSet,
  useHealth,
  useLayerDefs,
  useMaps,
  useManualObservation,
  useOfficialPoints,
  useUiPreferences,
  useUiPreferencesSet,
} from '@/lib/queries'
import type { TerrainHeightmap } from '@/lib/types'
import { useUi } from '@/stores/ui'
import { useEngine } from '@/stores/engine'
import { confirmAllRouteLeave } from '@/stores/routeDraft'
import { isTaskActive } from '@/lib/patrol-state'
import { mapController } from './controller'
import { glass, pill } from './overlay-style'
import { MapSearch } from './MapSearch'
import { MapLegend } from './MapLegend'
import { Input } from '@/components/ui/input'
import { Checkbox } from '@/components/ui/checkbox'
import { useGeometry } from '@/lib/queries'
import { SpeciesPortrait } from './portraits'
import { sampleElevation } from './elevation-utils'

/* 地图四角的浮动控件（DESIGN.md §4）：
 *   左上 地图切换 + 演示模式徽标   右上 图层
 *   左下 光标坐标                 右下 缩放 / 适应全图 */

export { glass, pill } from './overlay-style'

export function MapOverlay() {
  return (
    <div className="pointer-events-none absolute inset-0 z-[800] [&>*]:pointer-events-auto">
      <div data-map-name-occluder className="absolute top-3 left-3 flex items-center gap-2">
        <MapSwitcher />
        <ReadonlyBadge />
        <MapSearch />
      </div>
      <div data-map-name-occluder className="absolute top-3 right-3">
        <LayersButton />
      </div>
      <CursorReadout />
      <div
        data-map-name-occluder
        className={`absolute right-3 bottom-3 flex flex-col p-1 ${pill} [&_button]:rounded-full`}
      >
        <Tip content="放大" side="left">
          <Button variant="ghost" size="icon-sm" aria-label="放大" onClick={() => mapController.zoom(1)}>
            <Plus />
          </Button>
        </Tip>
        <Tip content="缩小" side="left">
          <Button variant="ghost" size="icon-sm" aria-label="缩小" onClick={() => mapController.zoom(-1)}>
            <Minus />
          </Button>
        </Tip>
        <div className="mx-1.5 my-0.5 h-px bg-border" />
        <Tip content="适应全图" side="left">
          <Button variant="ghost" size="icon-sm" aria-label="适应全图" onClick={() => mapController.fitWorld()}>
            <Maximize />
          </Button>
        </Tip>
        <FollowButton />
      </div>
    </div>
  )
}

/** 游戏常驻HUD、常驻扫描（含覆盖范围浮窗）与自动刷新按钮栏；点击名称直接切换，开启呈半透明绿。 */
export function CoordinatesPreference() {
  const query = useUiPreferences(), write = useUiPreferencesSet(), health = useHealth()
  const mid = useUi(s => s.mapId)
  const manual = useManualObservation(mid)
  const hudChecked = useUi(s => s.persistentCoordinates)
  const scanChecked = useUi(s => s.persistentScan)
  const autoRefreshChecked = useUi(s => s.persistentAutoRefresh)
  const persistentCoverage = useUi(s => s.persistentCoverage)
  const setPersistentCoverage = useUi(s => s.setPersistentCoverage)
  const setFollowPlayer = useUi(s => s.setFollowPlayer)
  const refreshIntervalItem = useConfigItem('快速扫描间隔(秒)')
  const refreshInterval = (() => {
    const raw = Number(refreshIntervalItem?.value)
    return Number.isFinite(raw) && raw >= 1.8 ? raw : 4.5
  })()
  const anyChecked = hudChecked || scanChecked
  const active = useEngine(s => isTaskActive(s.snapshot) || s.snapshot.recording_active === true)
  const connected = useEngine(s => s.connected)
  const disabled = active || write.isPending || !connected || !health.data || !query.data
  const toggleBtnCls = (on: boolean) =>
    `shrink-0 cursor-pointer rounded-md border px-2 py-0.5 text-[11px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
      on
        ? 'border-emerald-500/45 bg-emerald-500/20 text-emerald-700 dark:text-emerald-400'
        : 'border-transparent bg-transparent text-foreground hover:bg-muted'
    }`
  const handleToggleHud = () => {
    const next = !hudChecked
    if (next) setFollowPlayer(true)
    write.mutate({ persistent_coordinates: next })
  }
  const handleToggleScan = () => {
    const next = !scanChecked
    if (next) setFollowPlayer(true)
    write.mutate({ persistent_scan: next })
  }
  const handleCoverageChange = (val: 'off' | '60m' | '90m') => {
    setPersistentCoverage(val)
    if (!disabled) write.mutate({ persistent_coverage: val })
  }
  const coverageBadge = persistentCoverage === 'off' ? '覆盖关' : persistentCoverage
  const statusText = anyChecked
    ? manual.current
      ? `${scanChecked ? (autoRefreshChecked ? '常驻扫描·自动刷新中 · ' : '常驻扫描中 · ') : ''}X ${manual.current.x.toFixed(1)} · Y ${manual.current.y.toFixed(1)}${manual.current.heading === null ? ' · 朝向未确认' : ''}${scanChecked && manual.scanStats && manual.scanStats.visited > 0 ? ` · 今日已访 ${manual.scanStats.visited}` : ''}`
      : manual.stage
    : '常驻HUD仅显示坐标；常驻扫描在后台静默记录已访问刷新点、特殊奇波与奇波蛋'
  return <footer className="flex min-h-8 shrink-0 items-center gap-2 border-t bg-chrome px-4 py-1 text-[11px] text-muted-foreground">
    <Tip content="显示坐标并自动锁定地图跟随当前位置" side="top">
      <button
        type="button"
        aria-pressed={hudChecked}
        disabled={disabled}
        onClick={handleToggleHud}
        className={toggleBtnCls(hudChecked)}
      >
        常驻HUD
      </button>
    </Tip>
    <span className="h-3 w-px shrink-0 bg-border" aria-hidden />
    <div className="inline-flex shrink-0 items-center gap-0.5">
      <Tip
        content="自由探索时在后台持续识别特殊奇波与奇波蛋，并自动将所选 60m / 90m 范围内的点位计入今日已访问（每日 04:00 清空）；开启巡航时自动关闭避免冲突。"
        side="top"
      >
        <button
          type="button"
          aria-pressed={scanChecked}
          disabled={disabled}
          onClick={handleToggleScan}
          className={toggleBtnCls(scanChecked)}
        >
          常驻扫描
        </button>
      </Tip>
      <Popover>
        <PopoverTrigger asChild>
          <button
            type="button"
            disabled={disabled}
            aria-label="常驻覆盖范围设置"
            title="设置常驻扫描的覆盖显示与已访问半径（关闭 / 60m / 90m）"
            className={`inline-flex shrink-0 cursor-pointer items-center gap-0.5 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
              scanChecked && persistentCoverage !== 'off'
                ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400'
                : 'border-border/70 bg-muted/60 text-muted-foreground hover:bg-muted hover:text-foreground'
            }`}
          >
            <span>{coverageBadge}</span>
            <ChevronDown className="size-3" />
          </button>
        </PopoverTrigger>
        <PopoverContent side="top" align="start" className="w-[268px] p-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-xs font-medium text-foreground">
              <span className="h-2.5 w-3.5 shrink-0 rounded-sm" style={{ background: '#22c55e', opacity: 0.75 }} />
              常驻覆盖范围
            </span>
            <div
              role="radiogroup"
              aria-label="常驻覆盖半径"
              className="inline-flex shrink-0 items-center rounded-lg bg-muted p-0.5 text-[11px]"
            >
              {([
                ['off', '关闭'],
                ['60m', '60m'],
                ['90m', '90m'],
              ] as const).map(([val, text]) => (
                <button
                  key={val}
                  type="button"
                  role="radio"
                  aria-checked={persistentCoverage === val}
                  onClick={() => handleCoverageChange(val)}
                  className={`rounded-md px-2 py-0.5 font-medium transition-colors ${
                    persistentCoverage === val
                      ? val === 'off'
                        ? 'bg-card text-foreground shadow-xs'
                        : 'bg-emerald-500/20 text-emerald-700 shadow-xs dark:text-emerald-400'
                      : 'text-muted-foreground hover:text-foreground'
                  }`}
                >
                  {text}
                </button>
              ))}
            </div>
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-muted-foreground">
            60m 为常规探索扫描圈，90m 为配合「自动刷新」时的估计范围；范围内特殊奇波与奇波蛋自动计入今日已访问（每日 04:00 清空）。开启常驻扫描时持续显示覆盖图层。
          </p>
        </PopoverContent>
      </Popover>
    </div>
    <span className="h-3 w-px shrink-0 bg-border" aria-hidden />
    <Tip
      content={`开启后将在游戏前台每 ${refreshInterval} 秒自动切换一次角色以刷新扫描（默认 4.5 秒）。可在设置页中修改该数值，但不建议修改；此数值与执行飞行巡航任务时的 1/2/3 切人刷新间隔通用。开启巡航时会自动关闭。`}
      side="top"
    >
      <button
        type="button"
        aria-pressed={autoRefreshChecked}
        disabled={disabled}
        onClick={() => write.mutate({ persistent_auto_refresh: !autoRefreshChecked })}
        className={toggleBtnCls(autoRefreshChecked)}
      >
        自动刷新
      </button>
    </Tip>
    <span className="h-3 w-px shrink-0 bg-border" aria-hidden />
    <span role="status" aria-label="常驻观察状态" className="flex min-w-0 items-center gap-1.5 truncate">
      <span aria-hidden className={anyChecked ? (manual.current ? 'size-1.5 shrink-0 rounded-full bg-primary' : 'size-1.5 shrink-0 animate-pulse rounded-full bg-warning') : 'size-1.5 shrink-0 rounded-full bg-muted-foreground/35'} />
      <span className={anyChecked && manual.current ? 'font-mono font-medium text-foreground tabular-nums truncate' : 'truncate'}>
        {statusText}{query.data?.readonly ? ' · 仅本次会话' : ''}
      </span>
    </span>
    {(write.error || query.error) && <span role="alert" className="truncate text-destructive">{write.error?.message ?? query.error?.message}</span>}
  </footer>
}

/** 巡航/常驻观察跟随开关：开启后地图视图中心自动追着玩家走；拖动地图会临时关闭。 */
function FollowButton() {
  const follow = useUi((s) => s.followPlayer)
  const setFollow = useUi((s) => s.setFollowPlayer)
  const hudChecked = useUi((s) => s.persistentCoordinates)
  const scanChecked = useUi((s) => s.persistentScan)
  const active = useEngine((state) => isTaskActive(state.snapshot))
  return (
    <Tip content={follow ? '跟随玩家：开（拖动地图可暂停）' : '跟随玩家：关'} side="left">
      <Button
        variant="ghost"
        size="icon-sm"
        aria-label="跟随玩家"
        aria-pressed={follow}
        className={follow && (active || hudChecked || scanChecked) ? 'text-primary' : undefined}
        onClick={() => setFollow(!follow)}
      >
        <LocateFixed />
      </Button>
    </Tip>
  )
}

function MapSwitcher() {
  const { mapId } = useUi()
  const maps = useMaps()
  const active = useEngine(state => isTaskActive(state.snapshot) || state.snapshot.recording_active === true)
  const taskMap = useConfigItem('地图')
  const write = useConfigSet()
  const pending = useConfigPending()
  const mapPending = useMapPending()
  const preferences = useUiPreferencesSet()
  const health = useHealth()
  const select = async (mid: string) => {
    if (active || useEngine.getState().snapshot.recording_active) return
    const map = maps.data?.find(item => item.id === mid)
    if (!map || !(await confirmAllRouteLeave(false))) return
    useUi.setState({ mapTouched: true })
    try {
      await write.mutateAsync({ key: '地图', value: map.name })
      if (health.data) await preferences.mutateAsync({ last_map_id: mid })
    } catch { /* 错误在地图切换控件下显示。 */ }
  }
  const mapOrder = ['sprout_valley', 'felis']
  const sortedMaps = [...(maps.data ?? [])].sort((a, b) => {
    const ai = mapOrder.indexOf(a.id)
    const bi = mapOrder.indexOf(b.id)
    if (ai !== -1 || bi !== -1) return (ai === -1 ? 99 : ai) - (bi === -1 ? 99 : bi)
    return a.name.localeCompare(b.name, 'zh-CN')
  })
  return (
    <div className={`p-0.5 ${glass}`}>
      <Select
        aria-label="地图"
        className="h-9 w-40 rounded-xl border-0 bg-transparent font-medium"
        value={mapId}
        disabled={active || pending || mapPending || preferences.isPending}
        onValueChange={select}
        options={sortedMaps.map((m) => ({ value: m.id, label: m.name }))}
      />
      {!active &&
        taskMap &&
        taskMap.value !== mapId &&
        taskMap.value !== maps.data?.find((map) => map.id === mapId)?.name && (
          <Button
            size="sm"
            variant="ghost"
            className="h-7 w-full text-xs"
            disabled={active || pending || mapPending || preferences.isPending}
            onClick={() => select(mapId)}
          >
            设为执行地图
          </Button>
        )}
      {active && (
        <p className="px-2 pb-1 text-[10px] text-muted-foreground">
          执行：{String(taskMap?.value ?? '未知')} · 停止后可切图
        </p>
      )}
      {(write.error || preferences.error) && (
        <p role="alert" className="max-w-60 px-2 pb-1 text-xs text-destructive">
          切换失败：{write.error?.message ?? preferences.error?.message}
        </p>
      )}
    </div>
  )
}

function ReadonlyBadge() {
  const health = useHealth()
  if (!health.data || (!health.data.readonly && !health.data.simulate)) return null
  return (
    <Tip
      content={
        health.data.simulate
          ? health.data.readonly
            ? '替身引擎不发送游戏输入；任务配置只在本次会话生效，航线写入被禁用。'
            : '替身引擎不发送游戏输入；当前允许写入所配置的数据目录。'
          : '只读会话：写操作被禁用。'
      }
    >
      <Badge tone="warning" className="h-8 border border-warning/25 bg-card/90 px-3 backdrop-blur-md">
        {health.data.simulate ? (health.data.readonly ? '演示模式 · 不写盘' : '替身演示 · 可写') : '只读会话'}
      </Badge>
    </Tip>
  )
}

const COLLECTIBLE_LAYER_KEYS = new Set([
  'colBerry',
  'colHerb',
  'colFlower',
  'colFood',
  'colBuild',
  'colTrees',
  'colOther',
])

const EXPLORATION_LAYER_KEYS = new Set([
  'colChest',
  'colDailyChest',
  'colCollection',
  'colPuzzle',
  'colChallenge',
])

const ITEMIZED_LAYER_KEYS = new Set([...COLLECTIBLE_LAYER_KEYS, ...EXPLORATION_LAYER_KEYS])

const POINT_LAYER_KEYS = new Set(['spawns', 'visited', 'officialEggs', 'visitedEggs', ...ITEMIZED_LAYER_KEYS])

/** 图层由 MapView 统一实现与开关。 */
function LayersButton() {
  const defs = useLayerDefs()
  const [section, setSection] = useState('layers')
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const [expandedCats, setExpandedCats] = useState<Record<string, boolean>>({})
  const {
    mapId,
    layers,
    setLayer,
    layerProfilePage,
    resetPageLayers,
    portraitSpecies,
    setPortraitSpecies,
    hiddenCollectibles,
    setHiddenCollectibles,
    collectibleIcons,
    setCollectibleIcons,
  } = useUi()
  const geometry = useGeometry(mapId)
  const collectibleGroupOpen = expanded['采集材料'] === true || expanded['探索与宝箱'] === true
  const officialPoints = useOfficialPoints(mapId, collectibleGroupOpen)
  const catalog = officialPoints.data?.catalog ?? {}
  const hiddenList = hiddenCollectibles[mapId] ?? []
  const hiddenSet = new Set(hiddenList)
  const iconList = collectibleIcons[mapId] ?? []
  const iconSet = new Set(iconList)
  const allCollectibleIconNames = [...COLLECTIBLE_LAYER_KEYS].flatMap((k) =>
    (catalog[k] ?? []).filter((it) => Boolean(it.icon_key)).map((it) => it.name),
  )
  const anyCollectibleIconsOn = allCollectibleIconNames.some((n) => iconSet.has(n))
  const allExploreIconNames = [...EXPLORATION_LAYER_KEYS].flatMap((k) =>
    (catalog[k] ?? []).filter((it) => Boolean(it.icon_key)).map((it) => it.name),
  )
  const anyExploreIconsOn = allExploreIconNames.some((n) => iconSet.has(n))
  const eggIconsOn = iconSet.has('__officialEggs__')
  const allSpeciesIds = (geometry.data?.habitat_catalog?.species ?? []).map((s) => s.species_id)
  const selectedSpecies = portraitSpecies[mapId] ?? []
  const anyKiboIconsOn = selectedSpecies.length > 0 || eggIconsOn

  const toggleItemIcon = (name: string) => {
    const next = iconSet.has(name) ? iconList.filter((n) => n !== name) : [...iconList, name]
    setCollectibleIcons(mapId, next)
  }
  const setCategoryIcons = (layerKey: string, enable: boolean) => {
    const names = (catalog[layerKey] ?? []).filter((it) => Boolean(it.icon_key)).map((it) => it.name)
    const nameSet = new Set(names)
    const next = enable ? [...iconList, ...names] : iconList.filter((n) => !nameSet.has(n))
    setCollectibleIcons(mapId, next)
  }
  const toggleAllCollectibleIcons = () => {
    const colSet = new Set(allCollectibleIconNames)
    const next = anyCollectibleIconsOn
      ? iconList.filter((n) => !colSet.has(n))
      : [...iconList, ...allCollectibleIconNames]
    setCollectibleIcons(mapId, next)
  }
  const toggleAllExploreIcons = () => {
    const expSet = new Set(allExploreIconNames)
    const next = anyExploreIconsOn
      ? iconList.filter((n) => !expSet.has(n))
      : [...iconList, ...allExploreIconNames]
    setCollectibleIcons(mapId, next)
  }
  const toggleAllKiboIcons = () => {
    if (anyKiboIconsOn) {
      setPortraitSpecies(mapId, [])
      setCollectibleIcons(mapId, iconList.filter((n) => n !== '__officialEggs__'))
    } else {
      setPortraitSpecies(mapId, allSpeciesIds)
      if (!iconSet.has('__officialEggs__')) setCollectibleIcons(mapId, [...iconList, '__officialEggs__'])
    }
  }
  const toggleSubItemVisible = (layerKey: string, itemName: string, layerOn: boolean) => {
    const catItems = (catalog[layerKey] ?? []).map((it) => it.name)
    if (!layerOn) {
      // 分类总开关未开时点选某个具体材料：自动开启该分类，并仅显示所选材料
      setLayer(layerKey, true)
      const others = catItems.filter((n) => n !== itemName)
      const next = [...hiddenList.filter((n) => n !== itemName), ...others]
      setHiddenCollectibles(mapId, next)
      return
    }
    const isHidden = hiddenSet.has(itemName)
    const next = isHidden ? hiddenList.filter((n) => n !== itemName) : [...hiddenList, itemName]
    setHiddenCollectibles(mapId, next)
  }
  const setCategoryAllVisible = (layerKey: string, visible: boolean) => {
    const catSet = new Set((catalog[layerKey] ?? []).map((it) => it.name))
    if (visible) {
      setLayer(layerKey, true)
      setHiddenCollectibles(mapId, hiddenList.filter((n) => !catSet.has(n)))
    } else {
      setHiddenCollectibles(mapId, [...hiddenList, ...catSet])
    }
  }

  const rainbow = defs.data?.rainbow ?? []
  const locked = (key: string) => layerProfilePage === 'routes' && key === 'planned'
  const label = (key: string, fallback: string) =>
    key === 'planned'
      ? { patrol: '巡航航线', discoveries: '参考航线', gathering: '采集航线', routes: '当前编辑航线', history: '规划航线' }[layerProfilePage]
      : fallback.split(' · ')[0]
  const on = (defs.data?.layers ?? []).filter((l) => locked(l.key) || (layers[l.key] ?? l.default)).length
  const toggleGroup = (title: string, defaultOpen = false) =>
    setExpanded((prev) => ({ ...prev, [title]: !(prev[title] ?? defaultOpen) }))
  const toggleCat = (key: string) => setExpandedCats((prev) => ({ ...prev, [key]: !prev[key] }))
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" className={`h-10 gap-2 pr-2.5 pl-4 ${pill}`}>
          <Layers /> 图层
          <span className="min-w-6 rounded-full bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground tabular-nums">
            {on}
          </span>
        </Button>
      </PopoverTrigger>
      <PopoverContent
        aria-label="地图图层与图例"
        className="flex max-h-[75vh] w-[356px] flex-col overflow-hidden p-1.5"
      >
        <Segmented
          aria-label="地图浮层内容"
          className="shrink-0"
          value={section}
          onValueChange={setSection}
          options={[
            { value: 'layers', label: '图层开关' },
            { value: 'legend', label: '图例与坐标' },
          ]}
        />
        {section === 'legend' ? (
          <div className="min-h-0 overflow-y-auto">
            <MapLegend
              colors={Object.fromEntries((defs.data?.layers ?? []).map((layer) => [layer.key, layer.color]))}
              rainbow={rainbow}
            />
          </div>
        ) : (
          <>
            <div className="flex items-center justify-between px-2.5 pt-2.5 pb-1.5 text-xs text-muted-foreground">
              <span className="inline-flex items-center gap-1.5 font-medium text-foreground/80">
                当前视图：{PAGE_TITLES[layerProfilePage]}
              </span>
              <Button variant="ghost" size="sm" className="h-6 text-[11px]" onClick={resetPageLayers}>
                恢复默认
              </Button>
            </div>
            <div className="min-h-0 overflow-y-auto">
              {LAYER_GROUPS[layerProfilePage].map((group) => {
                const items = group.keys
                  .map((key) => defs.data?.layers.find((layer) => layer.key === key))
                  .filter((layer) => layer !== undefined)
                if (!items.length) return null
                const defaultOpen = group.defaultOpen ?? false
                const isOpen = !group.collapsible || (expanded[group.title] ?? defaultOpen)
                const activeCount = items.filter((l) => locked(l.key) || (layers[l.key] ?? l.default)).length
                const allOn = activeCount === items.length
                const isCollectibleGroup = group.title === '采集材料'
                const isExploreGroup = group.title === '探索与宝箱'
                const isKiboGroup = group.title === '奇波与蛋巢'
                const groupIconToggle = isKiboGroup
                  ? { on: anyKiboIconsOn, toggle: toggleAllKiboIcons, available: allSpeciesIds.length > 0 || true }
                  : isCollectibleGroup
                    ? { on: anyCollectibleIconsOn, toggle: toggleAllCollectibleIcons, available: allCollectibleIconNames.length > 0 }
                    : isExploreGroup
                      ? { on: anyExploreIconsOn, toggle: toggleAllExploreIcons, available: allExploreIconNames.length > 0 }
                      : null
                return (
                  <section key={group.title} className="border-t first:border-t-0">
                    {group.collapsible ? (
                      <div className="flex items-center justify-between gap-1 px-2 py-2">
                        <button
                          type="button"
                          onClick={() => toggleGroup(group.title, defaultOpen)}
                          className="flex min-w-0 flex-1 items-center gap-1.5 rounded-md px-0.5 py-0.5 text-left text-[12px] font-medium text-foreground/90 hover:bg-muted"
                        >
                          {isOpen ? (
                            <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
                          ) : (
                            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" />
                          )}
                          <span className="truncate">{group.title}</span>
                          <span className="ml-auto rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-normal text-muted-foreground tabular-nums">
                            {activeCount}/{items.length}
                          </span>
                        </button>
                        {isOpen && groupIconToggle?.available && (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-6 px-1.5 text-[11px]"
                            onClick={groupIconToggle.toggle}
                          >
                            {groupIconToggle.on ? '全圆点' : '全图标'}
                          </Button>
                        )}
                        {isOpen && (group.bulkToggle || isKiboGroup) && (
                          <>
                            <Button
                              variant="ghost"
                              size="sm"
                              className="h-6 px-1.5 text-[11px]"
                              disabled={allOn}
                              onClick={() => items.forEach((l) => !locked(l.key) && setLayer(l.key, true))}
                            >
                              全开
                            </Button>
                            <Button
                              variant="ghost"
                              size="sm"
                              className="h-6 px-1.5 text-[11px]"
                              disabled={activeCount === 0}
                              onClick={() => items.forEach((l) => !locked(l.key) && setLayer(l.key, false))}
                            >
                              全关
                            </Button>
                          </>
                        )}
                      </div>
                    ) : (
                      <h3 className="px-2.5 pt-3 pb-1 text-[11px] font-medium text-muted-foreground">{group.title}</h3>
                    )}
                    {isOpen &&
                      items.map((l) => {
                        const isPoint = POINT_LAYER_KEYS.has(l.key)
                        const isCollectible = ITEMIZED_LAYER_KEYS.has(l.key)
                        const layerOn = locked(l.key) || (layers[l.key] ?? l.default)
                        const subItems = isCollectible ? (catalog[l.key] ?? []) : []
                        const catOpen = isCollectible && expandedCats[l.key] === true
                        const catIconNames = subItems.filter((it) => Boolean(it.icon_key)).map((it) => it.name)
                        const anyCatIconOn = catIconNames.some((n) => iconSet.has(n))
                        const visibleSubCount = layerOn
                          ? subItems.filter((it) => !hiddenSet.has(it.name)).length
                          : 0
                        return (
                          <div key={l.key}>
                            <div
                              data-layer-key={l.key}
                              title={locked(l.key) ? '当前编辑航线保持可见；其他航线参考可单独开关。' : undefined}
                              className="flex items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-muted"
                            >
                              {isCollectible ? (
                                <button
                                  type="button"
                                  aria-label={`展开${label(l.key, l.label)}子项`}
                                  onClick={() => toggleCat(l.key)}
                                  className="grid size-5 shrink-0 place-items-center rounded text-muted-foreground hover:bg-background/70 hover:text-foreground"
                                >
                                  {catOpen ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
                                </button>
                              ) : null}
                              <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5">
                                {isPoint ? (
                                  <span className="grid w-4 shrink-0 place-items-center">
                                    <span
                                      className="size-2.5 rounded-full border border-[#0b0f14]"
                                      style={{ background: l.color }}
                                    />
                                  </span>
                                ) : (
                                  <span
                                    className="h-2.5 w-4 shrink-0 rounded-sm"
                                    style={{
                                      background:
                                        l.swatch === 'rainbow' ? `linear-gradient(90deg, ${rainbow.join(',')})` : l.color,
                                    }}
                                  />
                                )}
                                <span className="min-w-0 flex-1 truncate text-[13px] leading-snug">
                                  {label(l.key, l.label)}
                                </span>
                                {isCollectible && subItems.length > 0 && (
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.preventDefault()
                                      toggleCat(l.key)
                                    }}
                                    className="shrink-0 rounded-full bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground tabular-nums hover:text-foreground"
                                  >
                                    {layerOn ? `${visibleSubCount}/${subItems.length}种` : `${subItems.length}种`}
                                  </button>
                                )}
                              </label>
                              {l.key === 'officialEggs' && (
                                <button
                                  type="button"
                                  onClick={() => toggleItemIcon('__officialEggs__')}
                                  className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] transition-colors ${
                                    eggIconsOn
                                      ? 'bg-primary/15 font-medium text-primary'
                                      : 'bg-muted text-muted-foreground hover:text-foreground'
                                  }`}
                                  title="切换奇波蛋点位显示为图标或圆点（默认圆点）"
                                >
                                  {eggIconsOn ? '图标' : '圆点'}
                                </button>
                              )}
                              <Switch
                                aria-label={label(l.key, l.label)}
                                disabled={locked(l.key)}
                                checked={layerOn}
                                onCheckedChange={(v) => setLayer(l.key, v)}
                              />
                            </div>
                            {catOpen && (
                              <div className="mb-1 ml-5 border-l border-border/70 pl-2">
                                <div className="flex items-center justify-between gap-1 py-1 pr-1 text-[11px] text-muted-foreground">
                                  <div className="flex items-center gap-1">
                                    <button
                                      type="button"
                                      className="rounded px-1.5 py-0.5 hover:bg-muted hover:text-foreground"
                                      onClick={() => setCategoryAllVisible(l.key, true)}
                                    >
                                      全选
                                    </button>
                                    <button
                                      type="button"
                                      className="rounded px-1.5 py-0.5 hover:bg-muted hover:text-foreground"
                                      onClick={() => setCategoryAllVisible(l.key, false)}
                                    >
                                      全不选
                                    </button>
                                  </div>
                                  {catIconNames.length > 0 && (
                                    <button
                                      type="button"
                                      className="rounded px-1.5 py-0.5 hover:bg-muted hover:text-foreground"
                                      onClick={() => setCategoryIcons(l.key, !anyCatIconOn)}
                                    >
                                      {anyCatIconOn ? '恢复圆点' : '本类图标'}
                                    </button>
                                  )}
                                </div>
                                <div className="space-y-0.5 pr-1">
                                  {subItems.map((item) => {
                                    const checked = layerOn && !hiddenSet.has(item.name)
                                    const itemIconOn = iconSet.has(item.name)
                                    return (
                                      <div
                                        key={item.name}
                                        className="flex items-center gap-1.5 rounded-md px-1 py-1 hover:bg-muted"
                                      >
                                        <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5">
                                          <Checkbox
                                            aria-label={`显示${item.name}`}
                                            checked={checked}
                                            onCheckedChange={() => toggleSubItemVisible(l.key, item.name, layerOn)}
                                          />
                                          {item.icon_key ? (
                                            <SpeciesPortrait icon={item.icon_key} name={item.name} className="size-5 shrink-0" />
                                          ) : (
                                            <span
                                              className="grid size-5 shrink-0 place-items-center rounded-full border border-[#0b0f14]/40"
                                              style={{ background: l.color }}
                                            />
                                          )}
                                          <span className="min-w-0 flex-1 truncate text-xs">{item.name}</span>
                                          <span className="shrink-0 font-mono text-[10px] text-muted-foreground tabular-nums">
                                            {item.count}
                                          </span>
                                        </label>
                                        {item.icon_key && (
                                          <button
                                            type="button"
                                            onClick={() => toggleItemIcon(item.name)}
                                            className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] transition-colors ${
                                              itemIconOn
                                                ? 'bg-primary/15 font-medium text-primary'
                                                : 'bg-muted text-muted-foreground hover:text-foreground'
                                            }`}
                                            title={`切换${item.name}在地图上显示为图标或圆点`}
                                          >
                                            {itemIconOn ? '图标' : '圆点'}
                                          </button>
                                        )}
                                      </div>
                                    )
                                  })}
                                  {!subItems.length && (
                                    <p className="py-1.5 text-[11px] text-muted-foreground">当前地图暂无此类采集点</p>
                                  )}
                                </div>
                              </div>
                            )}
                          </div>
                        )
                      })}
                    {isOpen && isKiboGroup && <SpeciesFilters embedded />}
                  </section>
                )
              })}
            </div>
            <p className="shrink-0 px-2.5 py-2 text-[11px] text-muted-foreground">
              网格为世界单位，不是米；原点只是参考。图例与业务含义见上方分段。
            </p>
          </>
        )}
      </PopoverContent>
    </Popover>
  )
}

function SpeciesFilters({ embedded = false }: { embedded?: boolean }) {
  const mid = useUi((state) => state.mapId)
  const selected = useUi((state) => state.portraitSpecies[mid]) ?? []
  const setSelected = useUi((state) => state.setPortraitSpecies)
  const geometry = useGeometry(mid)
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const species = geometry.data?.habitat_catalog?.species ?? []
  const trimmed = query.trim().toLocaleLowerCase()
  const matches = trimmed
    ? species.filter((item) => `${item.name} ${item.species_id} ${item.iconography_num ?? ''}`.toLocaleLowerCase().includes(trimmed))
    : species
  const selectedSet = new Set(selected)
  const allMatchedSelected = matches.length > 0 && matches.every((item) => selectedSet.has(item.species_id))
  const selectAllMatches = () => {
    const merged = new Set(selected)
    for (const item of matches) merged.add(item.species_id)
    setSelected(mid, [...merged])
  }
  return (
    <div className={embedded ? 'mt-1 border-t border-border/60 px-2 pt-1.5 pb-1.5' : 'border-t px-2 py-2'}>
      <div className="flex items-center justify-between gap-1">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="flex min-w-0 flex-1 items-center gap-1.5 rounded-md px-0.5 py-0.5 text-left text-[12px] font-medium text-foreground/90 hover:bg-muted"
        >
          {open ? (
            <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
          ) : (
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" />
          )}
          <span className="truncate">奇波头像显示</span>
          <span className="ml-auto rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-normal text-muted-foreground tabular-nums">
            {selected.length}/{species.length}
          </span>
        </button>
        {open && (
          <div className="flex items-center gap-0.5">
            <Button variant="ghost" size="sm" className="h-6 px-2 text-[11px]" disabled={!matches.length || allMatchedSelected} onClick={selectAllMatches}>
              {trimmed ? '全选匹配' : '全选'}
            </Button>
            <Button variant="ghost" size="sm" className="h-6 px-2 text-[11px]" disabled={!selected.length} onClick={() => setSelected(mid, [])}>
              恢复圆点
            </Button>
          </div>
        )}
      </div>
      {open && (
        <div className="px-0.5 pt-2">
          <p className="mb-2 text-[11px] leading-relaxed text-muted-foreground">默认圆点；勾选后对应栖息地换为奇波头像，支持全选或按名称、编号筛选。</p>
          <Input aria-label="搜索奇波物种" placeholder="名称、图鉴编号或物种ID" value={query} onChange={(event) => setQuery(event.target.value)} />
          <p className="mt-2 text-[11px] text-muted-foreground tabular-nums">已选 {selected.length}/{species.length} 种{trimmed ? ` · 匹配 ${matches.length} 种` : ''}</p>
          <div className="mt-1.5 max-h-60 space-y-0.5 overflow-y-auto pr-0.5">
            {matches.map((item) => <label key={item.species_id} className="flex cursor-pointer items-center gap-2 rounded-lg px-1.5 py-1 hover:bg-muted">
              <Checkbox aria-label={`显示${item.name}头像`} checked={selectedSet.has(item.species_id)} onCheckedChange={(checked) => setSelected(mid, checked ? [...selected, item.species_id] : selected.filter((id) => id !== item.species_id))} />
              <SpeciesPortrait icon={item.portrait_key} name={item.name} className="size-6 shrink-0" />
              <span className="min-w-0 flex-1 truncate text-xs">{item.name}</span><span className="shrink-0 font-mono text-[10px] text-muted-foreground tabular-nums">{item.iconography_num ? `No.${item.iconography_num}` : ''}</span>
            </label>)}
            {!species.length && <p className="py-2 text-xs text-muted-foreground">当前数据目录未安装物种详情，保留原圆点。</p>}
          </div>
        </div>
      )}
    </div>
  )
}

function decodeTerrain(t?: TerrainHeightmap | null) {
  if (!t || !t.d || t.w < 2 || t.h < 2) return null
  try {
    const bin = atob(t.d)
    const raw = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i++) raw[i] = bin.charCodeAt(i)
    if (raw.length < t.w * t.h) return null
    return { ...t, raw }
  } catch {
    return null
  }
}

function sampleTerrain(t: ReturnType<typeof decodeTerrain>, mapX: number, mapY: number): number | null {
  if (!t) return null
  const sc = t.scale || 1
  const wx = mapX / sc + (t.ox || 0)
  const wz = mapY / sc + (t.oz || 0)
  const fx = Math.max(0, Math.min(t.w - 1, (wx - t.x0) / t.cell))
  const fz = Math.max(0, Math.min(t.h - 1, (wz - t.z0) / t.cell))
  const c0 = Math.min(t.w - 2, Math.floor(fx))
  const r0 = Math.min(t.h - 2, Math.floor(fz))
  const tx = fx - c0
  const tz = fz - r0
  const v00 = t.min + t.raw[c0 * t.h + r0] * t.step
  const v10 = t.min + t.raw[(c0 + 1) * t.h + r0] * t.step
  const v01 = t.min + t.raw[c0 * t.h + (r0 + 1)] * t.step
  const v11 = t.min + t.raw[(c0 + 1) * t.h + (r0 + 1)] * t.step
  const v = (v00 * (1 - tx) + v10 * tx) * (1 - tz) + (v01 * (1 - tx) + v11 * tx) * tz
  return Number.isFinite(v) ? v : null
}

function CursorReadout() {
  const ref = useRef<HTMLSpanElement>(null)
  const mapId = useUi((s) => s.mapId)
  const geometry = useGeometry(mapId)
  const terrain = useMemo(() => decodeTerrain(geometry.data?.terrain), [geometry.data?.terrain])
  useEffect(
    () =>
      mapController.onCursor((c) => {
        if (!ref.current) return
        if (!c || !Number.isFinite(c.x) || !Number.isFinite(c.y)) {
          ref.current.textContent = '—'
          return
        }
        let z: number | null = null
        try {
          z = sampleElevation(geometry.data?.elevation, c.x, c.y) ?? sampleTerrain(terrain, c.x, c.y)
        } catch {
          z = null
        }
        ref.current.textContent = z !== null && Number.isFinite(z) ? `${c.x.toFixed(0)}, ${c.y.toFixed(0)} · 地面 ${z.toFixed(1)}` : `${c.x.toFixed(0)}, ${c.y.toFixed(0)}`
      }),
    [geometry.data?.elevation, terrain],
  )
  return (
    <div data-map-name-occluder className={`absolute bottom-3 left-3 flex h-9 items-center gap-2 px-4 text-xs ${pill}`}>
      <span className="text-muted-foreground">坐标</span>
      <span ref={ref} className="min-w-20 font-mono tabular-nums">
        —
      </span>
    </div>
  )
}
