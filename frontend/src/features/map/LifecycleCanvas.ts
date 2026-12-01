import L from 'leaflet'

// Leaflet 1.9.4的内部重绘入口；显式限定适配面，不改写第三方模块或吞绘制错误。
const redraw = (L.Canvas.prototype as L.Canvas & { _redraw: () => void })._redraw

/** 卸载后的排队动画帧不得访问已销毁的Canvas上下文。 */
export class LifecycleCanvas extends L.Canvas {
  private attached = false
  onAdd(map: L.Map): this {
    this.attached = true
    super.onAdd(map)
    return this
  }
  onRemove(map: L.Map): this {
    this.attached = false
    super.onRemove(map)
    return this
  }
  _redraw() {
    if (this.attached) redraw.call(this)
  }
}
