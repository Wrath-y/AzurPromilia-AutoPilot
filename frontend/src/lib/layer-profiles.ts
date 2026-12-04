/** 每个任务页独立的显示偏好；只影响图层，不改业务数据或统计。 */
export const MAP_VIEWS = ['patrol', 'discoveries', 'gathering', 'routes', 'history'] as const
export type MapViewPage = (typeof MAP_VIEWS)[number]
export type LayerFlags = Record<string, boolean>
export type LayerProfiles = Partial<Record<MapViewPage, LayerFlags>>
export const PAGE_TITLES: Record<MapViewPage, string> = {
  patrol: '巡航',
  discoveries: '发现',
  gathering: '采集',
  routes: '线路',
  history: '记录',
}
const base: LayerFlags = {
  diagnostics: false,
  bounds: true,
  origin: true,
  grid: false,
  names: false,
  tp: true,
  target: false,
  coverage: false,
  estimated: false,
  estCoverage: false,
  otherRoutes: false,
  visited: false,
  spawns: false,
  planned: false,
  sightings: false,
  eggs: false,
  weakSignals: false,
  macroPlan: false,
  officialEggs: false,
  visitedEggs: false,
  colTrees: false,
  colBuild: false,
  colFlower: false,
  colHerb: false,
  colFood: false,
  colBerry: false,
  colOther: false,
  colChest: false,
  colDailyChest: false,
  colCollection: false,
  colPuzzle: false,
  colChallenge: false,
}
const presets: Record<MapViewPage, LayerFlags> = {
  patrol: {
    ...base,
    target: true,
    planned: true,
    coverage: true,
    estimated: true,
    estCoverage: true,
    visited: true,
    spawns: true,
    eggs: true,
    sightings: true,
  },
  discoveries: { ...base, sightings: true, eggs: true },
  gathering: { ...base, planned: true, tp: true },
  routes: { ...base, planned: true, spawns: true, visited: true },
  history: { ...base, planned: true, coverage: true, estimated: true, estCoverage: true, target: true },
}
export const isMapView = (value: unknown): value is MapViewPage => MAP_VIEWS.some((page) => page === value)
export const mapViewFor = (page: unknown, previous: unknown = 'patrol'): MapViewPage =>
  isMapView(page) ? page : isMapView(previous) ? previous : 'patrol'
export function boolFlags(value: unknown): LayerFlags {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {}
  return Object.fromEntries(Object.entries(value).filter(([, flag]) => typeof flag === 'boolean'))
}
export function cleanProfiles(value: unknown): LayerProfiles {
  if (!value || typeof value !== 'object') return {}
  const record = value as Record<string, unknown>
  return Object.fromEntries(MAP_VIEWS.filter((page) => page in record).map((page) => [page, boolFlags(record[page])]))
}
export const resolveLayers = (
  page: MapViewPage,
  defaults: LayerFlags = {},
  overrides: LayerFlags = {},
): LayerFlags => ({ ...defaults, ...presets[page], ...boolFlags(overrides) })
export function migrateLayers(value: unknown) {
  const state = value && typeof value === 'object' ? (value as Record<string, unknown>) : {}
  const page = mapViewFor(state.page, state.layerProfilePage)
  const profiles = state.layerProfiles ? cleanProfiles(state.layerProfiles) : { [page]: boolFlags(state.layers) }
  return { ...state, layerProfilePage: page, layerProfiles: profiles }
}
export type LayerGroupDef = {
  title: string
  keys: string[]
  collapsible?: boolean
  defaultOpen?: boolean
  bulkToggle?: boolean
}
const evidence: LayerGroupDef = {
  title: '发现与标记',
  keys: ['sightings', 'eggs', 'weakSignals'],
  collapsible: true,
  defaultOpen: true,
}
const kiboPoints: LayerGroupDef = {
  title: '奇波与蛋巢',
  keys: ['spawns', 'visited', 'officialEggs', 'visitedEggs'],
  collapsible: true,
  defaultOpen: true,
}
const flight: LayerGroupDef = {
  title: '航线与飞行',
  keys: ['planned', 'target', 'coverage', 'estimated', 'estCoverage', 'otherRoutes', 'macroPlan', 'diagnostics'],
  collapsible: true,
  defaultOpen: true,
}
const collectibles: LayerGroupDef = {
  title: '采集材料',
  keys: ['colBerry', 'colHerb', 'colFlower', 'colFood', 'colBuild', 'colTrees', 'colOther'],
  collapsible: true,
  defaultOpen: false,
  bulkToggle: true,
}
const exploration: LayerGroupDef = {
  title: '探索与宝箱',
  keys: ['colChest', 'colDailyChest', 'colCollection', 'colPuzzle', 'colChallenge'],
  collapsible: true,
  defaultOpen: false,
  bulkToggle: true,
}
const shared: LayerGroupDef = {
  title: '地图辅助',
  keys: ['tp', 'names', 'bounds', 'origin', 'grid'],
  collapsible: true,
  defaultOpen: false,
}
export const LAYER_GROUPS: Record<MapViewPage, LayerGroupDef[]> = {
  patrol: [evidence, kiboPoints, flight, collectibles, exploration, shared],
  discoveries: [evidence, kiboPoints, { ...flight, defaultOpen: false }, collectibles, exploration, shared],
  gathering: [{ ...collectibles, defaultOpen: true }, exploration, { ...flight, title: '采集航线' }, kiboPoints, evidence, shared],
  routes: [{ ...flight, title: '编辑与航线' }, kiboPoints, evidence, collectibles, exploration, shared],
  history: [{ ...flight, title: '飞行记录与覆盖' }, evidence, kiboPoints, collectibles, exploration, shared],
}
