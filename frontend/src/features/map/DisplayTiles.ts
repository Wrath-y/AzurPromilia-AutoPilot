import L from 'leaflet'
import { api } from '@/lib/api'
import type { TilesMeta } from '@/lib/types'

export type BaseImageState = 'loading' | 'ready' | 'failed'
// Leaflet 1.9.4 用 round(zoom) 选择整数瓦片层，却用实际 zoom 剔除。
// z1 从视图 zoom 0.5 开始可见；两处都接受 0.5 和 0.75。
const detailMinZoom = 0.5

class DetailTiles extends L.TileLayer {
  // redraw() 会清空瓦片并直接使用小数 zoom；按正常视图更新入口复用整数瓦片层。
  declare private _resetView: () => void
  private retries = new WeakMap<HTMLElement, { attempt: number; timer?: ReturnType<typeof setTimeout> }>()

  constructor(url: string, bounds: L.LatLngBounds, minZ: number, maxZ: number, hasOverview: boolean) {
    super(url, {
      tileSize: 512,
      minZoom: hasOverview ? detailMinZoom : -1,
      minNativeZoom: Math.max(1, minZ),
      maxNativeZoom: maxZ,
      bounds,
      noWrap: true,
      keepBuffer: 1,
      updateWhenIdle: true,
      updateWhenZooming: false,
      pane: 'baseImagePane',
      zIndex: 1,
    })
    const cancelRetry = ({ tile }: L.TileEvent) => {
      clearTimeout(this.retries.get(tile)?.timer)
      this.retries.delete(tile)
    }
    this.on('tileunload', cancelRetry).on('tileabort', cancelRetry)
  }

  getEvents() {
    const events = super.getEvents?.() ?? {}
    // 即时缩放会触发 viewprereset。世界 CRS 不变，无需抛弃已加载的同代瓦片。
    delete events.viewprereset
    return events
  }

  setNativeRange(minZ: number, maxZ: number, hasOverview: boolean) {
    const options = this.options
    options.minZoom = hasOverview ? detailMinZoom : -1
    options.minNativeZoom = Math.max(1, minZ)
    options.maxNativeZoom = maxZ
    const zoom = this._map.getZoom()
    const next = zoom < options.minZoom ? undefined : Math.max(options.minNativeZoom, Math.min(maxZ, Math.round(zoom)))
    if (next !== this._tileZoom) this._resetView()
  }

  protected _tileOnError(done: L.DoneCallback, tile: HTMLImageElement, error: Error) {
    const url = tile.getAttribute('src')
    if (!url || url === L.Util.emptyImageUrl) return
    const retry = this.retries.get(tile) ?? { attempt: 0 }
    if (retry.timer) return
    if (retry.attempt >= 2) {
      super._tileOnError(done, tile, error)
      return
    }
    // 只重试坏瓦片；不掀掉当前细层或已成功的相邻瓦片，也不改变 URL。
    retry.timer = setTimeout(() => {
      retry.timer = undefined
      if (tile.getAttribute('src') === url) tile.setAttribute('src', url)
    }, 500 * ++retry.attempt)
    this.retries.set(tile, retry)
  }
}

/** 粗底始终锚定整个世界；每代只维护一个细瓦片层，随原生层发布逐级提高。 */
export class DisplayTiles {
  private overview?: L.ImageOverlay
  private detail?: DetailTiles
  private generation?: string
  private fingerprint?: string
  private overviewRetry?: ReturnType<typeof setTimeout>
  private overviewFailed = false
  private detailReady = false
  private readiness: BaseImageState = 'loading'
  private minZ = 0
  private maxZ = 0
  private disposed = false

  constructor(private map: L.Map, private mid: string, private bounds: L.LatLngBounds,
    private onState: (state: BaseImageState) => void = () => {}) {}

  update(meta: TilesMeta) {
    if (this.disposed) return
    const generation = (meta.display_revision ?? (meta.available ? meta.revision : '') ?? '').split(':')[0]
    // 元数据未就绪时留存同代粗底；已知换源/换代不把上一张图当作保底。
    if (this.generation !== undefined && (meta.state === 'changed' || meta.state === 'unavailable' ||
        (meta.fingerprint && this.fingerprint && meta.fingerprint !== this.fingerprint) ||
        (generation && generation !== this.generation))) this.clear()
    if (!meta.available) return

    const first = this.generation === undefined
    this.generation = generation
    this.fingerprint = meta.fingerprint ?? this.fingerprint
    const minZ = meta.min_z ?? 0
    const maxZ = meta.max_z ?? 0
    if (!first && this.minZ === minZ && this.maxZ === maxZ) return
    this.minZ = minZ
    this.maxZ = maxZ
    const url = api.tileUrl(this.mid, generation)
    if (minZ === 0 && !this.overview && !this.overviewRetry && !this.overviewFailed) this.loadOverview(url)
    if (maxZ === 0) return
    const hasOverview = minZ === 0 && !this.overviewFailed
    if (this.detail) {
      this.detail.setNativeRange(minZ, maxZ, hasOverview)
    } else {
      const layer = new DetailTiles(url, this.bounds, minZ, maxZ, hasOverview)
      this.detail = layer
      layer.on('tileload', () => {
        this.detailReady = true
        if (this.minZ > 0 || this.overviewFailed) this.setReadiness('ready')
      })
      layer.on('tileerror', () => {
        if ((this.minZ > 0 || this.overviewFailed) && !this.detailReady) this.setReadiness('failed')
      })
      layer.addTo(this.map)
    }
  }

  private loadOverview(template: string, attempt = 0) {
    const url = template.replace('{z}', '0').replace('{x}', '0').replace('{y}', '0')
    const layer = L.imageOverlay(url, this.bounds, { pane: 'baseImagePane', interactive: false, zIndex: 0, alt: '' })
    this.overview = layer
    layer.once('load', () => {
      if (this.overview === layer) this.setReadiness('ready')
    })
    layer.once('error', () => {
      if (this.overview !== layer) return
      layer.remove().off()
      this.overview = undefined
      if (attempt < 2) this.overviewRetry = setTimeout(() => {
        this.overviewRetry = undefined
        this.loadOverview(template, attempt + 1)
      }, 500 * (attempt + 1))
      else {
        this.overviewFailed = true
        // 兼容无 z0 或粗底损坏：已有细层在低倍也可兜底，不另解码原图。
        this.detail?.setNativeRange(this.minZ, this.maxZ, false)
        this.setReadiness(this.detailReady ? 'ready' : this.detail ? 'loading' : 'failed')
      }
    })
    layer.addTo(this.map)
  }

  private setReadiness(state: BaseImageState) {
    if (this.readiness === state) return
    this.readiness = state
    if (!this.disposed) this.onState(state)
  }

  private clear() {
    clearTimeout(this.overviewRetry)
    this.overviewRetry = undefined
    // 先 remove，Leaflet 依赖 remove 事件解绑图层在地图上的监听。
    this.overview?.remove().off()
    this.detail?.remove().off()
    this.overview = this.detail = undefined
    this.fingerprint = this.generation = undefined
    this.overviewFailed = this.detailReady = false
    this.setReadiness('loading')
  }

  remove() {
    this.disposed = true
    this.clear()
  }
}
