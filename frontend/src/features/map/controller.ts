import type L from 'leaflet'

// 这里只构造 Leaflet 坐标元组，避免控制器把 Leaflet 运行时拉进首屏依赖。
const toLatLng = (x: number, y: number): [number, number] => [y, x]

/* 地图外的组件（任务面板、发现卡片、航点列表）通过这里操控视口，不直接拿 Leaflet 实例。 */
export const motionOptions = (seconds: number) => {
  const duration = document.documentElement.dataset.motion === 'reduced' ? 0 : seconds
  return { duration, animate: duration > 0 }
}
let current: { map: L.Map; world: L.LatLngBounds } | null = null

type Cursor = { x: number; y: number } | null
const readySubs = new Set<() => void>()
const cursorSubs = new Set<(c: Cursor) => void>()

export function fitWorldToHeight(map: L.Map, world: L.LatLngBounds, animate = false) {
  const size = map.getSize()
  if (size.x <= 0 || size.y <= 0) return
  const nw = map.project(world.getNorthWest(), 0)
  const se = map.project(world.getSouthEast(), 0)
  const worldH0 = Math.abs(se.y - nw.y)
  if (worldH0 <= 0) {
    map.fitBounds(world, { padding: [0, 0], animate })
    return
  }
  const rawZoom = Math.log2(size.y / worldH0)
  const zoom = Math.max(map.getMinZoom(), Math.min(map.getMaxZoom(), rawZoom))
  map.setView(world.getCenter(), zoom, animate ? motionOptions(0.4) : { animate: false })
}

export const mapController = {
  attach(map: L.Map, world: L.LatLngBounds) {
    current = { map, world }
    readySubs.forEach((fn) => fn())
    // 调试钩子：WebView2 开发者工具里可用 __kiboMap 检查视口
    if (import.meta.env.DEV) (window as unknown as { __kiboMap?: L.Map }).__kiboMap = map
  },
  detach(map: L.Map) {
    if (current?.map === map) current = null
  },
  onReady(fn: () => void) {
    readySubs.add(fn)
    if (current) fn()
    return () => void readySubs.delete(fn)
  },
  zoom(delta: number) {
    current?.map.setZoom(current.map.getZoom() + delta)
  },
  fitWorld() {
    if (!current) return
    fitWorldToHeight(current.map, current.world, true)
  },
  flyTo(x: number, y: number, zoom?: number) {
    current?.map.flyTo(toLatLng(x, y), zoom ?? Math.max(current.map.getZoom(), 4), motionOptions(0.5))
  },
  fitPoints(points: [number, number][]) {
    if (!current || points.length === 0) return
    const latlngs = points.map(([x, y]) => toLatLng(x, y))
    current.map.flyToBounds(latlngs as unknown as L.LatLngBoundsExpression, {
      padding: [110, 110],
      maxZoom: 3,
      ...motionOptions(0.5),
    })
  },

  /* 光标世界坐标：高频事件，订阅者直接改 DOM，不走 React 状态 */
  emitCursor(c: Cursor) {
    cursorSubs.forEach((fn) => fn(c))
  },
  onCursor(fn: (c: Cursor) => void) {
    cursorSubs.add(fn)
    return () => void cursorSubs.delete(fn)
  },
}
