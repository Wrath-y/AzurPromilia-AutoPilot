import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
// 假Canvas不创建DOM，只验证卸载门控及基类委托；真实绘制仍由Edge流程验证。
const stub = `export default { Canvas: class {
  added=0;removed=0;drawn=0;fail=false;
  onAdd(){this.added++} onRemove(){this.removed++}
  _redraw(){if(this.fail)throw new Error('合成绘制失败');this.drawn++}
} }`
const url = `data:text/javascript;base64,${Buffer.from(stub).toString('base64')}`
const source = await readFile(new URL('../src/features/map/LifecycleCanvas.ts', import.meta.url), 'utf8')
const output = ts
  .transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  })
  .outputText.replace(/['"]leaflet['"]/g, JSON.stringify(url))
const { LifecycleCanvas } = await import(`data:text/javascript;base64,${Buffer.from(output).toString('base64')}`)
const canvas = new LifecycleCanvas()
canvas._redraw()
assert.equal(canvas.drawn, 0)
assert.strictEqual(canvas.onAdd({}), canvas)
canvas._redraw()
assert.equal(canvas.drawn, 1)
canvas.fail = true
assert.throws(() => canvas._redraw(), /合成绘制失败/)
canvas.onRemove({})
canvas._redraw()
assert.equal(canvas.drawn, 1)
assert.equal(canvas.removed, 1)
canvas.fail = false
canvas.onAdd({})
canvas._redraw()
assert.equal(canvas.drawn, 2)
assert.equal(canvas.added, 2)
console.log('地图Canvas生命周期：卸载前后排队帧、重新挂载和真实错误不吞掉回归通过')

// 覆盖层事件/仿射变换用真实类执行，画布与地图只替身，不加载浏览器或游戏。
const dataUrl = (text) => `data:text/javascript;base64,${Buffer.from(text).toString('base64')}`
class Point {
  constructor(x, y) {
    this.x = x
    this.y = y
  }
  add(p) {
    return new Point(this.x + p.x, this.y + p.y)
  }
  subtract(p) {
    return new Point(this.x - p.x, this.y - p.y)
  }
  divideBy(n) {
    return new Point(this.x / n, this.y / n)
  }
  round() {
    return new Point(Math.round(this.x), Math.round(this.y))
  }
  distanceTo(p) {
    return Math.hypot(this.x - p.x, this.y - p.y)
  }
}
const canvases = []
globalThis.document = {
  createElement: () => {
    const element = {
      width: 0,
      height: 0,
      style: {},
      setAttribute() {},
      remove() {
        this.removed = true
      },
    }
    canvases.push(element)
    return element
  },
}
globalThis.window = { devicePixelRatio: 2 }
let raf = 0
const frames = new Map()
globalThis.requestAnimationFrame = (fn) => {
  frames.set(++raf, fn)
  return raf
}
globalThis.cancelAnimationFrame = (id) => frames.delete(id)
const flush = () => {
  const pending = [...frames.values()]
  frames.clear()
  pending.forEach((fn) => fn())
}
globalThis.__coverageLeaflet = {
  Layer: class {},
  DomUtil: {
    setPosition(element, p) {
      element.offset = p
      element.scale = 1
    },
    setTransform(element, p, scale) {
      element.offset = p
      element.scale = scale
    },
  },
}
globalThis.__coveragePaints = 0
const coverageSource = await readFile(new URL('../src/features/map/CoverageLayer.ts', import.meta.url), 'utf8')
const coverageJs = ts
  .transpileModule(coverageSource, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  })
  .outputText.replace(/['"]leaflet['"]/g, JSON.stringify(dataUrl('export default globalThis.__coverageLeaflet')))
  .replace(
    /['"]\.\/coverage-mask['"]/g,
    JSON.stringify(
      dataUrl('export const compactCoveragePath=p=>p;export const paintCoverage=()=>{globalThis.__coveragePaints++}'),
    ),
  )
const { CoverageLayer } = await import(dataUrl(coverageJs))
let center = { lat: 0, lng: 0 },
  zoom = 2,
  pane = new Point(0, 0)
const size = new Point(800, 600),
  events = new Map()
const project = (point, z = zoom) => new Point(point.lng * 2 ** z, -point.lat * 2 ** z)
const pixelOrigin = () => project(center).subtract(size.divideBy(2)).add(pane).round()
const map = {
  getCenter: () => center,
  getZoom: () => zoom,
  getSize: () => size,
  project: (point, z = zoom) => project(Array.isArray(point) ? { lat: point[0], lng: point[1] } : point, z),
  getZoomScale: (next, previous) => 2 ** (next - previous),
  containerPointToLayerPoint: (p) => new Point(p.x ?? p[0], p.y ?? p[1]).subtract(pane),
  containerPointToLatLng: (p) => {
    const at = new Point(p[0], p[1]).subtract(pane).add(pixelOrigin())
    return { lat: -at.y / 2 ** zoom, lng: at.x / 2 ** zoom }
  },
  getPane: () => ({ style: {}, appendChild() {} }),
  on(names, fn, context) {
    for (const name of names.split(' ')) events.set(name, { fn, context })
  },
  off(names, fn, context) {
    for (const name of names.split(' ')) {
      assert.equal(events.get(name)?.fn, fn)
      assert.equal(events.get(name)?.context, context)
      events.delete(name)
    }
  },
}
const fire = (name, value) => {
  const event = events.get(name)
  if (event) event.fn.call(event.context, value)
}
const layer = new CoverageLayer()
layer.onAdd(map)
flush()
assert.equal(globalThis.__coveragePaints, 1)
assert.match(canvases[0].className, /leaflet-zoom-animated/)
assert.doesNotMatch(canvases[0].className, /leaflet-zoom-hide/)
const world = { lat: 4, lng: 7 }
let base = project(world).subtract(pixelOrigin()).subtract(canvases[0].offset)
zoom = 3.35
center = { lat: 8, lng: 12 }
pane = new Point(17, -9)
fire('move')
let expected = project(world).subtract(pixelOrigin())
let displayed = canvases[0].offset.add(new Point(base.x * canvases[0].scale, base.y * canvases[0].scale))
assert.ok(displayed.distanceTo(expected) < 1e-8)
assert.equal(globalThis.__coveragePaints, 1, '动画中不逐帧重绘覆盖并集')
const target = { lat: -5, lng: 30 },
  targetZoom = 4
fire('zoomanim', { center: target, zoom: targetZoom })
expected = project(world, targetZoom).subtract(project(target, targetZoom).subtract(size.divideBy(2)).add(pane).round())
displayed = canvases[0].offset.add(new Point(base.x * canvases[0].scale, base.y * canvases[0].scale))
assert.ok(displayed.distanceTo(expected) < 1e-8)
layer.setVisibility({ coverage: false })
flush()
assert.equal(globalThis.__coveragePaints, 1, 'CSS缩放未结束时不重置正在过渡的变换')
zoom = targetZoom
center = target
fire('zoomend')
flush()
assert.equal(globalThis.__coveragePaints, 2)
assert.equal(canvases[0].scale, 1)
center = { lat: -3000, lng: 4000 }
fire('move')
flush()
assert.equal(globalThis.__coveragePaints, 3, '远距离跨出旧视口后按需补绘')
layer.setData([], { boundary: [], holes: [] })
const late = [...frames.values()][0]
layer.onRemove(map)
assert.equal(events.size, 0)
assert.equal(frames.size, 0)
late()
assert.equal(globalThis.__coveragePaints, 3)
assert.ok(canvases.every((element) => element.width === 0 && element.height === 0))
layer.onAdd(map)
flush()
assert.equal(globalThis.__coveragePaints, 4)
layer.onRemove(map)
for (const key of [
  'document',
  'window',
  'requestAnimationFrame',
  'cancelAnimationFrame',
  '__coverageLeaflet',
  '__coveragePaints',
])
  delete globalThis[key]
console.log('计划覆盖动画：平移/小数缩放/非零pane/zoomanim对齐、结束重绘及卸载回收通过')
