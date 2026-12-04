import L from 'leaflet'
import { compactCoveragePath, paintCoverage, type CoverageBoundary, type CoverageSpec } from './coverage-mask'

/** 常驻Canvas覆盖层；复用三个画布，按整组遮罩求并集，不为每条路线分配画布。 */
export class CoverageLayer extends L.Layer {
  private canvas = document.createElement('canvas')
  private mask = document.createElement('canvas')
  private tint = document.createElement('canvas')
  private mapInstance: L.Map | null = null
  private pending = 0
  private drawOrigin: L.LatLng | null = null
  private drawZoom = 0
  private drawSize: [number, number] = [0, 0]
  private zoomAnimating = false
  private specs: CoverageSpec[] = []
  private trajectorySpecs: CoverageSpec[] = []
  private persistentSpecs: CoverageSpec[] = []
  private geometry: CoverageBoundary = { boundary: [], holes: [] }
  private visible: Record<string, boolean> = {}
  onAdd(map: L.Map): this {
    this.mapInstance = map
    this.canvas.className = 'leaflet-layer leaflet-zoom-animated map-coverage-canvas'
    this.canvas.style.pointerEvents = 'none'
    this.canvas.setAttribute('aria-hidden', 'true')
    const pane = map.getPane('coveragePane') ?? map.createPane('coveragePane')
    pane.style.zIndex = '350'
    pane.style.pointerEvents = 'none'
    pane.appendChild(this.canvas)
    map.on('move zoom', this.followView, this)
    map.on('zoomanim', this.animateZoom, this)
    map.on('zoomend', this.finishZoom, this)
    map.on('moveend viewreset resize', this.schedule, this)
    this.schedule()
    return this
  }
  onRemove(map: L.Map): this {
    map.off('move zoom', this.followView, this)
    map.off('zoomanim', this.animateZoom, this)
    map.off('zoomend', this.finishZoom, this)
    map.off('moveend viewreset resize', this.schedule, this)
    cancelAnimationFrame(this.pending)
    this.pending = 0
    this.canvas.remove()
    this.mapInstance = null
    this.drawOrigin = null
    this.zoomAnimating = false
    this.canvas.width = this.mask.width = this.tint.width = 0
    this.canvas.height = this.mask.height = this.tint.height = 0
    return this
  }
  setData(specs: CoverageSpec[], geometry: CoverageBoundary) {
    this.specs = specs.map((spec) => ({ ...spec, paths: spec.paths.map(compactCoveragePath) }))
    this.geometry = geometry
    this.schedule()
  }
  setTrajectory(specs: CoverageSpec[]) {
    // 线和扫掠直接共用已投影路径；不再次精简出第二种显示形状。
    this.trajectorySpecs = specs
    this.schedule()
  }
  setPersistent(specs: CoverageSpec[]) {
    this.persistentSpecs = specs
    this.schedule()
  }
  setVisibility(visible: Record<string, boolean>) {
    this.visible = visible
    this.schedule()
  }
  /** 动画帧只变换已有位图；结束再按当前DPR重绘，不在每帧重算覆盖并集。 */
  private followView() {
    const map = this.mapInstance
    if (map && !this.zoomAnimating) this.transform(map.getCenter(), map.getZoom(), true)
  }
  private animateZoom(event: L.ZoomAnimEvent) {
    this.zoomAnimating = true
    this.transform(event.center, event.zoom)
  }
  private finishZoom() {
    this.zoomAnimating = false
    this.schedule()
  }
  private transform(center: L.LatLng, zoom: number, refreshOutside = false) {
    const map = this.mapInstance
    if (!map || !this.drawOrigin) return
    // 用公开坐标API还原目标像素原点，包含当前mapPane的平移偏移。
    const origin = map
      .project(center, zoom)
      .subtract(map.getSize().divideBy(2))
      .subtract(map.containerPointToLayerPoint([0, 0]))
      .round()
    const offset = map.project(this.drawOrigin, zoom).subtract(origin)
    const scale = map.getZoomScale(zoom, this.drawZoom)
    L.DomUtil.setTransform(this.canvas, offset, scale)
    if (refreshOutside) {
      const focus = map.containerPointToLayerPoint(map.getSize().divideBy(2))
      // 跨很远的航线时，中心离开缓存位图才补绘，避免把旧视口外的覆盖一直留空。
      if (
        focus.x < offset.x + 32 ||
        focus.y < offset.y + 32 ||
        focus.x > offset.x + this.drawSize[0] * scale - 32 ||
        focus.y > offset.y + this.drawSize[1] * scale - 32
      )
        this.schedule()
    }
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
    if (!map || this.zoomAnimating) return
    const size = map.getSize(),
      padding = 96,
      width = size.x + 2 * padding,
      height = size.y + 2 * padding
    const ratio = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(8_000_000 / (width * height)))
    const pixelWidth = Math.max(1, Math.ceil(width * ratio)),
      pixelHeight = Math.max(1, Math.ceil(height * ratio))
    if (this.canvas.width !== pixelWidth) this.canvas.width = pixelWidth
    if (this.canvas.height !== pixelHeight) this.canvas.height = pixelHeight
    this.canvas.style.width = `${width}px`
    this.canvas.style.height = `${height}px`
    this.drawOrigin = map.containerPointToLatLng([-padding, -padding])
    this.drawZoom = map.getZoom()
    this.drawSize = [width, height]
    L.DomUtil.setPosition(this.canvas, map.containerPointToLayerPoint([-padding, -padding]))
    const scale = map.project([0, 1]).distanceTo(map.project([0, 0]))
    paintCoverage(
      this.canvas,
      this.mask,
      this.tint,
      [...this.specs, ...this.trajectorySpecs, ...this.persistentSpecs],
      this.geometry,
      (point) => {
        const projected = map.latLngToContainerPoint([point.y, point.x])
        return { x: projected.x + padding, y: projected.y + padding }
      },
      scale,
      ratio,
      this.visible,
    )
  }
}
