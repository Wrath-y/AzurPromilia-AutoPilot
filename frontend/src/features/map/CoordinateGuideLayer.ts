import L from 'leaflet'
import { coordinateLabel, guidePlan, paintCoordinateGuides, type GuidePalette } from './coordinate-guides'

/** 单Canvas参考层：平移复用节点，辅助图形不参与命中或修改坐标。 */
export class CoordinateGuideLayer extends L.Layer {
  private canvas = document.createElement('canvas')
  private mapInstance: L.Map | null = null
  private pending = 0
  private grid = false
  private origin = true
  private palette: GuidePalette = { grid: '#94a3b8', origin: '#e2e8f0', outline: '#0a1425' }
  constructor(private world: [number, number]) {
    super()
  }
  onAdd(map: L.Map): this {
    this.mapInstance = map
    this.canvas.className = 'leaflet-layer leaflet-zoom-hide map-coordinate-guides'
    this.canvas.style.pointerEvents = 'none'
    this.canvas.setAttribute('role', 'img')
    const pane = map.getPane('coordinatePane') ?? map.createPane('coordinatePane')
    pane.style.zIndex = '320'
    pane.style.pointerEvents = 'none'
    pane.appendChild(this.canvas)
    map.on('moveend zoomend resize', this.schedule, this)
    this.schedule()
    return this
  }
  onRemove(map: L.Map): this {
    map.off('moveend zoomend resize', this.schedule, this)
    cancelAnimationFrame(this.pending)
    this.pending = 0
    this.mapInstance = null
    this.canvas.remove()
    this.canvas.width = this.canvas.height = 0
    return this
  }
  setDisplay(layers: Record<string, boolean>, palette?: Partial<GuidePalette>) {
    this.grid = layers.grid ?? false
    this.origin = layers.origin ?? true
    this.palette = { ...this.palette, ...palette }
    this.schedule()
  }
  private schedule() {
    if (this.pending || !this.mapInstance) return
    this.pending = requestAnimationFrame(() => {
      this.pending = 0
      this.render()
    })
  }
  private render() {
    const map = this.mapInstance
    if (!map) return
    const size = map.getSize()
    if (size.x <= 0 || size.y <= 0) return
    this.canvas.style.width = size.x + 'px'
    this.canvas.style.height = size.y + 'px'
    L.DomUtil.setPosition(this.canvas, map.containerPointToLayerPoint([0, 0]))
    const view = map.getBounds(),
      center = map.project([0, 0])
    const plan = guidePlan(
      this.world,
      { minX: view.getWest(), maxX: view.getEast(), minY: view.getSouth(), maxY: view.getNorth() },
      [map.project([0, 1]).distanceTo(center), map.project([1, 0]).distanceTo(center)],
    )
    this.canvas.hidden = (!this.grid && !this.origin) || !plan.bounds
    const text = `坐标参考：${this.grid ? '网格间距' + coordinateLabel(plan.step) + '世界单位（非米）；' : ''}${this.origin ? (plan.origin ? '世界原点(0,0)；' : '原点在当前视口外；') : ''}X向右，Y向上`
    this.canvas.setAttribute('aria-label', text)
    paintCoordinateGuides(this.canvas, plan, (x, y) => map.latLngToContainerPoint([y, x]), size.x, size.y, {
      grid: this.grid,
      origin: this.origin,
      ratio: window.devicePixelRatio || 1,
      palette: this.palette,
    })
  }
}
