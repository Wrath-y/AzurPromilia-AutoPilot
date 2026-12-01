import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const url = (source) => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`
const compile = async (name) =>
  ts.transpileModule(await readFile(new URL('../src/features/map/' + name + '.ts', import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText
const layoutUrl = url(await compile('name-layout'))
const { layoutNames, namesOverlap, NAME_HEIGHT, NAME_MAX_WIDTH, NAME_MAX_COUNT } = await import(layoutUrl)
let checks = 0
const equal = (a, b) => {
  assert.deepEqual(a, b)
  checks++
}
const yes = (v) => {
  assert.ok(v)
  checks++
}
const view = { width: 960, height: 700 }
const point = (id, x, y, width = 80) => ({ id, x, y, width })
const clear = (plan, viewport, obstacles = []) => {
  for (const box of plan) {
    yes(
      box.left >= 4 &&
        box.top >= 4 &&
        box.left + box.width <= viewport.width - 4 &&
        box.top + box.height <= viewport.height - 4,
    )
    yes(box.width <= NAME_MAX_WIDTH && box.height === NAME_HEIGHT)
    yes(obstacles.every((obstacle) => !namesOverlap(box, obstacle)))
  }
  yes(plan.every((box, i) => plan.slice(i + 1).every((other) => !namesOverlap(box, other))))
}
equal(layoutNames([], view), [])
for (const viewport of [
  { width: 0, height: 700 },
  { width: 960, height: -1 },
  { width: Infinity, height: 700 },
  { width: 960, height: NaN },
])
  equal(layoutNames([point('a', 50, 50)], viewport), [])
const sparse = [point('a', 60, 60), point('b', 400, 300), point('c', 800, 500)]
equal(layoutNames(sparse, view).length, 3)
clear(layoutNames(sparse, view), view)
equal(layoutNames(sparse, view), layoutNames([...sparse].reverse(), view))
equal(sparse[0], point('a', 60, 60))
equal(
  layoutNames([point('outside', -1, 10), point('nan', NaN, 10), point('', 10, 10), point('width', 10, 10, -1)], view),
  [],
)
const corners = [point('tl', 1, 1, 120), point('tr', 959, 1, 120), point('bl', 1, 699, 120), point('br', 959, 699, 120)]
clear(layoutNames(corners, view), view)
const long = layoutNames([point('long', 100, 100, 10000)], view)
equal(long[0].width, NAME_MAX_WIDTH)
const obstacles = [
  { left: 30, top: 10, width: 180, height: 90 },
  { left: 600, top: 550, width: 330, height: 140 },
]
clear(layoutNames(sparse, view, { obstacles }), view, obstacles)
equal(layoutNames(sparse, view, { obstacles: [{ left: 0, top: 0, width: 10000, height: 10000 }] }), [])
equal(layoutNames(sparse, view, { maxLabels: 0 }), [])
equal(layoutNames(sparse, view, { maxLabels: NaN }), [])
equal(layoutNames(sparse, view, { maxLabels: 1, selectedId: 'c' })[0].id, 'c')
equal(layoutNames([point('__proto__', 120, 200), point('constructor', 500, 400)], view).length, 2)
equal(layoutNames([point('a', 50, 80), point('a', 90, 80)], view).length, 1)
const before = layoutNames(sparse, view)
const moved = sparse.map((p) => ({ ...p, x: p.x + 1, y: p.y + 1 }))
equal(
  layoutNames(moved, view, { previous: before }).map((p) => [p.id, p.side]),
  before.map((p) => [p.id, p.side]),
)
// 仿真高倍地图：5000个源点只有有限数量落在此屏幕视口内，点符号需优先可见。
const dense = Array.from({ length: 5000 }, (_, i) => point('point-' + i, (i % 100) * 38, Math.floor(i / 100) * 56, 120))
const densePlan = layoutNames(dense, view, { obstacles, selectedId: 'point-511' })
yes(densePlan.length > 0 && densePlan.length < dense.length && densePlan.length <= NAME_MAX_COUNT)
equal(densePlan[0].id, 'point-511')
clear(densePlan, view, obstacles)
yes(layoutNames(dense, { width: 1200, height: 900 }, { maxLabels: 10000 }).length <= NAME_MAX_COUNT)
clear(layoutNames(dense, { width: 628, height: 700 }, { obstacles }), { width: 628, height: 700 }, obstacles)

// 真实名称层配替身DOM/Leaflet，验证复用、开关、帧/观察器/事件清理；实际矩形另由Edge核对。
const globals = ['document', 'getComputedStyle', 'ResizeObserver', 'requestAnimationFrame', 'cancelAnimationFrame']
const originals = new Map(globals.map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]))
const frames = new Map()
let frameId = 0
const observers = []
let created = 0
const leaflet = url(`export default {LayerGroup:class {
 layers=new Set();onAdd(map){this._map=map;return this}onRemove(){this._map=null;return this}
 addLayer(marker){this.layers.add(marker);return this}removeLayer(marker){this.layers.delete(marker);return this}
 clearLayers(){this.layers.clear();return this}
},divIcon:options=>options,marker:(position,options)=>globalThis.__nameMarker(position,options)}`)
try {
  Object.defineProperty(globalThis, 'document', {
    configurable: true,
    value: {
      createElement: (kind) =>
        kind === 'canvas'
          ? { getContext: () => ({ measureText: (text) => ({ width: text.length * 7 }) }) }
          : {
              dataset: {},
              className: '',
              textContent: '',
              setAttribute(name, value) {
                this[name] = value
              },
            },
      querySelectorAll: () => [],
    },
  })
  Object.defineProperty(globalThis, 'getComputedStyle', { configurable: true, value: () => ({ fontFamily: 'Arial' }) })
  Object.defineProperty(globalThis, 'ResizeObserver', {
    configurable: true,
    value: class {
      constructor(fn) {
        this.fn = fn
        observers.push(this)
      }
      observe() {}
      disconnect() {
        this.disconnected = true
      }
    },
  })
  Object.defineProperty(globalThis, 'requestAnimationFrame', {
    configurable: true,
    value: (fn) => {
      frames.set(++frameId, fn)
      return frameId
    },
  })
  Object.defineProperty(globalThis, 'cancelAnimationFrame', { configurable: true, value: (id) => frames.delete(id) })
  globalThis.__nameMarker = (position, options) => {
    created++
    return {
      position,
      options,
      addTo(group) {
        group.addLayer(this)
        return this
      },
      setLatLng(value) {
        this.position = value
        return this
      },
      setIcon(value) {
        this.options.icon = value
        return this
      },
    }
  }
  let compiled = await compile('NameLabelLayer')
  compiled = compiled
    .replace(/['"]leaflet['"]/g, JSON.stringify(leaflet))
    .replace(/['"]\.\/name-layout['"]/g, JSON.stringify(layoutUrl))
  const { NameLabelLayer } = await import(url(compiled))
  const map = {
    zoom: 3,
    events: new Map(),
    getContainer: () => ({ getBoundingClientRect: () => ({ left: 0, top: 0 }) }),
    getZoom() {
      return this.zoom
    },
    getSize: () => ({ x: 960, y: 700 }),
    latLngToContainerPoint: ([y, x]) => ({ x, y }),
    on(names, fn, context) {
      this.events.set(names, { fn, context })
      return this
    },
    off(names) {
      this.events.delete(names)
      return this
    },
  }
  const fire = () => {
    for (const { fn, context } of map.events.values()) fn.call(context)
  }
  const flush = () => {
    const pending = [...frames.values()]
    frames.clear()
    pending.forEach((fn) => fn())
  }
  const sources = [
    { point_id: 'a', name: '甲名称', x: 100, y: 100 },
    { point_id: 'b', name: '乙名称', x: 400, y: 400 },
  ]
  const layer = new NameLabelLayer(sources)
  layer.onAdd(map)
  layer.setDisplay(true, null)
  equal(frames.size, 1)
  flush()
  equal(layer.layers.size, 2)
  const first = [...layer.layers][0]
  equal(first.options.interactive, false)
  equal(first.options.keyboard, false)
  const count = created
  fire()
  flush()
  equal(created, count)
  yes(layer.layers.has(first))
  layer.setDisplay(true, 'b')
  flush()
  equal(created, count)
  yes([...layer.layers].some((marker) => marker.options.icon.html.className.includes('map-name-selected')))
  map.zoom = 2
  fire()
  flush()
  equal(layer.layers.size, 0)
  map.zoom = 3
  fire()
  flush()
  equal(layer.layers.size, 2)
  layer.setDisplay(false, null)
  flush()
  equal(layer.layers.size, 0)
  layer.setDisplay(true, null)
  flush()
  equal(layer.layers.size, 2)
  layer.setPoints([{ point_id: 'c', name: '新名称', x: 200, y: 200 }])
  flush()
  equal(layer.layers.size, 1)
  layer.setPoints(Array.from({ length: 2500 }, (_, i) => ({ point_id: String(i), name: '名称' + i, x: 200, y: 200 })))
  flush()
  yes(layer.widths.size <= 2048)
  fire()
  yes(frames.size > 0)
  layer.onRemove(map)
  equal(frames.size, 0)
  equal(map.events.size, 0)
  equal(layer.layers.size, 0)
  yes(observers[0].disconnected)
  observers[0].fn()
  equal(frames.size, 0)
  layer.onAdd(map)
  flush()
  yes(layer.layers.size > 0)
  layer.onRemove(map)
  yes(observers.every((observer) => observer.disconnected))
} finally {
  delete globalThis.__nameMarker
  for (const [name, descriptor] of originals) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor)
    else delete globalThis[name]
  }
}
console.log(`地图名称：${checks}项断言通过（5000点、避让/裁剪/预算/选中优先、顺序稳定、节点复用和卸载清理）`)
