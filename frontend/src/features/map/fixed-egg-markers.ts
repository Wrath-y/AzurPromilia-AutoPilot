import L from 'leaflet'
import type { FixedEggCatalog, MapPointDetails } from '@/lib/types'
import { fixedEggPoint, fixedEggSites } from '@/features/discoveries/fixed-egg-catalog'
import { toLatLng } from './crs'
import { bindLandmarkKeys } from './landmarks'

/** 独立参考标记；不生成Discovery，不借用观测位置或观测选择状态。 */
export function drawFixedEggCatalog(
  group: L.LayerGroup, mid: string, catalog: FixedEggCatalog | undefined, color: string,
  inspect: (point: MapPointDetails) => void,
) {
  for (const site of fixedEggSites(catalog)) {
    const point = fixedEggPoint(mid, site, catalog?.source_url)
    const label = `巢穴参考 · ${point.name} · 目录坐标 ${point.x.toFixed(1)}, ${point.y.toFixed(1)} · 来源 ${point.source} · 非本轮发现或实测`
    const symbol = document.createElement('span')
    symbol.className = 'block size-5 rounded-full border-2 border-dashed bg-transparent'
    symbol.style.borderColor = color
    symbol.setAttribute('aria-hidden', 'true')
    const text = document.createElement('span')
    text.textContent = label
    const marker = L.marker(toLatLng(point.x, point.y), {
      icon: L.divIcon({ html: symbol, className: 'map-landmark', iconSize: [20, 20], iconAnchor: [10, 10] }),
      keyboard: true, bubblingMouseEvents: true, title: label, zIndexOffset: -100,
    })
    let unbind: (() => void) | undefined
    marker.on('add', () => {
      unbind?.()
      const element = marker.getElement()
      element?.setAttribute('aria-label', label)
      if (element) unbind = bindLandmarkKeys(element, () => inspect(point))
    }).on('remove', () => {
      unbind?.()
      unbind = undefined
    }).bindTooltip(text).on('click', () => inspect(point)).addTo(group)
  }
  return () => { group.clearLayers() }
}
