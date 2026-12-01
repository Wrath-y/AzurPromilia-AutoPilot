import L from 'leaflet'
import { api } from '@/lib/api'

// 无显示金字塔时只请求当前视口；一个在途请求、一个已显示图层，不积压拖动请求。
export function addViewportImage(map: L.Map, mid: string, revision: string | undefined, W: number, H: number) {
  let disposed = false
  let timer: ReturnType<typeof setTimeout> | undefined
  let shown: L.ImageOverlay | undefined
  let pending: L.ImageOverlay | undefined
  let shownUrl = ''
  const request = () => {
    const view = map.getBounds()
    const west = Math.max(-W / 2, view.getWest()), east = Math.min(W / 2, view.getEast())
    const south = Math.max(-H / 2, view.getSouth()), north = Math.min(H / 2, view.getNorth())
    if (east <= west || north <= south) return null
    const bounds = L.latLngBounds([south, west], [north, east])
    const pixels = Math.abs(map.project([north, east]).x - map.project([north, west]).x)
    const width = Math.max(1, Math.min(2048, Math.ceil(pixels * Math.min(window.devicePixelRatio || 1, 2))))
    const region = [(west + W / 2) / W, (H / 2 - north) / H, (east + W / 2) / W, (H / 2 - south) / H]
    return { bounds, url: api.imageRegionUrl(mid, width, region, revision) }
  }
  const update = () => {
    if (disposed || pending) return
    const next = request()
    if (!next || next.url === shownUrl) return
    const overlay = L.imageOverlay(next.url, next.bounds, { pane: 'baseImagePane' })
    pending = overlay
    // 下载期间仍显示上一幅；完成后只接收当前视口，过时响应不闪回旧位置。
    overlay.setOpacity(0)
    const finish = (loaded: boolean) => {
      if (disposed) return
      overlay.off()
      pending = undefined
      const wanted = request()
      if (loaded && wanted?.url === next.url) {
        shown?.remove()
        shown = overlay
        shownUrl = next.url
        overlay.setOpacity(1)
      } else overlay.remove()
      if (wanted && wanted.url !== next.url) update()
    }
    overlay.once('load', () => finish(true)).once('error', () => finish(false)).addTo(map)
  }
  const schedule = () => {
    clearTimeout(timer)
    timer = setTimeout(update, 120)
  }
  map.on('moveend resize', schedule)
  schedule()
  return () => {
    disposed = true
    clearTimeout(timer)
    map.off('moveend resize', schedule)
    pending?.off().remove()
    shown?.off().remove()
  }
}
