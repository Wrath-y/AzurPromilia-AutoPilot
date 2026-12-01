import L from 'leaflet'
import type { Spawn } from '@/lib/types'
import { layoutNames, NAME_HEIGHT, NAME_MAX_WIDTH, type NameBox, type NamePlacement } from './name-layout'

/** 名称只作说明：按ID复用DOM，不拦命中/键盘，不随运行目标刷新重建。 */
export class NameLabelLayer extends L.LayerGroup {
  private mapInstance: L.Map | null = null
  private pending = 0
  private controls: ResizeObserver | null = null
  private enabled = false
  private selected: string | null = null
  private previous: NamePlacement[] = []
  private labels = new Map<string, { marker: L.Marker; label: HTMLSpanElement; width: number; side: string }>()
  private widths = new Map<string, number>()
  private measure = document.createElement('canvas').getContext('2d')
  constructor(private points: Spawn[]) {
    super()
  }
  onAdd(map: L.Map): this {
    super.onAdd(map)
    this.mapInstance = map
    if (this.measure) this.measure.font = `400 11px ${getComputedStyle(map.getContainer()).fontFamily}`
    map.on('moveend zoomend resize', this.schedule, this)
    this.controls = new ResizeObserver(() => this.schedule())
    document.querySelectorAll('[data-map-name-occluder]').forEach((element) => this.controls?.observe(element))
    this.schedule()
    return this
  }
  onRemove(map: L.Map): this {
    map.off('moveend zoomend resize', this.schedule, this)
    this.controls?.disconnect()
    this.controls = null
    cancelAnimationFrame(this.pending)
    this.pending = 0
    this.clearNames()
    this.widths.clear()
    this.mapInstance = null
    super.onRemove(map)
    return this
  }
  setPoints(points: Spawn[]) {
    if (this.points === points) return
    this.points = points
    this.previous = []
    this.schedule()
  }
  setDisplay(enabled: boolean, selected: string | null) {
    this.enabled = enabled
    this.selected = selected
    this.schedule()
  }
  private clearNames() {
    this.clearLayers()
    this.labels.clear()
    this.previous = []
  }
  private schedule() {
    if (this.pending || !this.mapInstance) return
    this.pending = requestAnimationFrame(() => {
      this.pending = 0
      this.render()
    })
  }
  private measureName(name: string) {
    const existing = this.widths.get(name)
    if (existing !== undefined) return existing
    const width = Math.ceil(Math.min(NAME_MAX_WIDTH, (this.measure?.measureText(name).width ?? name.length * 11) + 6))
    if (this.widths.size >= 2048) {
      const first = this.widths.keys().next().value
      if (first !== undefined) this.widths.delete(first)
    }
    this.widths.set(name, width)
    return width
  }
  private obstacles(map: L.Map): NameBox[] {
    const bounds = map.getContainer().getBoundingClientRect()
    return [...document.querySelectorAll<HTMLElement>('[data-map-name-occluder]')].map((element) => {
      const rect = element.getBoundingClientRect()
      return { left: rect.left - bounds.left, top: rect.top - bounds.top, width: rect.width, height: rect.height }
    })
  }
  private render() {
    const map = this.mapInstance
    if (!map) return
    if (!this.enabled || map.getZoom() < 3) {
      this.clearNames()
      return
    }
    const size = map.getSize()
    const projected = new Map<string, { point: Spawn; x: number; y: number }>()
    const candidates = []
    for (const point of this.points) {
      const position = map.latLngToContainerPoint([point.y, point.x])
      if (position.x < 0 || position.x > size.x || position.y < 0 || position.y > size.y) continue
      if (projected.has(point.point_id)) continue
      projected.set(point.point_id, { point, ...position })
      candidates.push({ id: point.point_id, x: position.x, y: position.y, width: this.measureName(point.name) })
    }
    const placements = layoutNames(
      candidates,
      { width: size.x, height: size.y },
      { selectedId: this.selected, previous: this.previous, obstacles: this.obstacles(map) },
    )
    const keep = new Set(placements.map((item) => item.id))
    for (const [id, entry] of this.labels)
      if (!keep.has(id)) {
        this.removeLayer(entry.marker)
        this.labels.delete(id)
      }
    for (const placement of placements) {
      const entry = projected.get(placement.id)
      if (!entry) continue
      let cached = this.labels.get(placement.id)
      const anchor: [number, number] = [entry.x - placement.left, entry.y - placement.top]
      if (!cached) {
        const label = document.createElement('span')
        label.setAttribute('aria-hidden', 'true')
        label.dataset.pointId = placement.id
        const marker = L.marker([entry.point.y, entry.point.x], {
          interactive: false,
          keyboard: false,
          icon: L.divIcon({
            html: label,
            className: 'map-name-label',
            iconSize: [placement.width, NAME_HEIGHT],
            iconAnchor: anchor,
          }),
        }).addTo(this)
        cached = { marker, label, width: placement.width, side: placement.side }
        this.labels.set(placement.id, cached)
      } else {
        cached.marker.setLatLng([entry.point.y, entry.point.x])
        if (cached.width !== placement.width || cached.side !== placement.side) {
          cached.marker.setIcon(
            L.divIcon({
              html: cached.label,
              className: 'map-name-label',
              iconSize: [placement.width, NAME_HEIGHT],
              iconAnchor: anchor,
            }),
          )
          cached.width = placement.width
          cached.side = placement.side
        }
      }
      const className = 'map-spawn-name' + (placement.id === this.selected ? ' map-name-selected' : '')
      if (cached.label.className !== className) cached.label.className = className
      if (cached.label.textContent !== entry.point.name) cached.label.textContent = entry.point.name
    }
    this.previous = placements
  }
}
