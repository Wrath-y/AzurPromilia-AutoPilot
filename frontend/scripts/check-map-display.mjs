import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
import { readDisplayTileRect } from './map-display-helpers.mjs'

// 真实 Leaflet 地图/网格逻辑，DOM、图片事件和时钟隔离；不会发出任何请求。
class Element {
  constructor(tag = 'div') {
    this.tagName = tag.toUpperCase()
    this.style = {}
    this.children = []
    this.attributes = new Map()
    this.className = ''
    this.clientWidth = 800
    this.clientHeight = 600
    this.classList = {
      add: (name) => { this.className += ` ${name}` },
      remove: (name) => { this.className = this.className.split(/\s+/).filter((item) => item !== name).join(' ') },
      contains: (name) => this.className.split(/\s+/).includes(name),
    }
  }
  appendChild(child) {
    child.parentNode?.removeChild(child)
    if (child.tagName === 'FRAGMENT') {
      for (const part of [...child.children]) this.appendChild(part)
      return child
    }
    this.children.push(child)
    child.parentNode = this
    return child
  }
  removeChild(child) {
    this.children.splice(this.children.indexOf(child), 1)
    child.parentNode = null
  }
  addEventListener(type, fn) { (this.events ??= {})[type] = fn }
  removeEventListener(type) { delete this.events?.[type] }
  setAttribute(key, value) { this.attributes.set(key, value) }
  getAttribute(key) { return this.attributes.get(key) ?? null }
  set src(value) { this.setAttribute('src', value) }
  get src() { return this.getAttribute('src') }
  get firstChild() { return this.children[0] }
  fire(type) { (this.events?.[type] ?? this[`on${type}`])?.(new Error(`合成图片 ${type}`)) }
}
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { platform: 'Win32', userAgent: 'Node' } })
const root = new Element('html')
root.style.transform = root.style.transition = root.style.MozPerspective = ''
globalThis.window = { devicePixelRatio: 1, setTimeout, clearTimeout, location: { href: 'http://127.0.0.1/' } }
globalThis.document = {
  documentElement: root,
  createElement: (tag) => new Element(tag),
  createDocumentFragment: () => new Element('fragment'),
}
const { default: L } = await import('leaflet')
const script = async (path) => readFile(new URL(path, import.meta.url), 'utf8')
const transpile = (source) => ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const fromJs = (code) => import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`)
globalThis.__displayLeaflet = L
globalThis.__displayApi = { tileUrl: (mid, generation) => `/api/maps/${mid}/tiles/{z}/{x}/{y}?v=${generation}` }
const source = await script('../src/features/map/DisplayTiles.ts')
const { DisplayTiles } = await fromJs(transpile(source)
  .replace(/import L from ['"]leaflet['"];?/, 'const L = globalThis.__displayLeaflet;')
  .replace(/import \{ api \} from ['"]@\/lib\/api['"];?/, 'const api = globalThis.__displayApi;'))
const { makeWorldCrs, worldBounds } = await fromJs(transpile(await script('../src/features/map/crs.ts'))
  .replace(/import L from ['"]leaflet['"];?/, 'const L = globalThis.__displayLeaflet;'))
const view = await script('../src/features/map/MapView.tsx')
const { WorldMap } = await fromJs('const L = globalThis.__displayLeaflet;\n' + transpile(
  view.slice(view.indexOf('class WorldMap'), view.indexOf('function LeafletMap')) + '\nexport { WorldMap }',
))
const bounds = worldBounds(8192, 8192)
const map = new WorldMap(new Element(), {
  crs: makeWorldCrs(8192, 8192, 512), zoomSnap: 0.25, zoomAnimation: false, fadeAnimation: false,
  minZoom: -1, maxZoom: 6, zoomControl: false, attributionControl: false,
  dragging: false, trackResize: false, keyboard: false, scrollWheelZoom: false,
}).setView([0, 0], 0.25)
const pane = map.createPane('baseImagePane')
const states = []
const display = new DisplayTiles(map, 'island', bounds, (state) => states.push(state))
const image = () => pane.children.find((child) => child.tagName === 'IMG')
const grid = () => pane.children.find((child) => child.tagName === 'DIV')
const current = (z) => (grid()?.children ?? []).flatMap((level) => level.children)
  .filter((tile) => tile.src?.includes(`/tiles/${z}/`))
const meta = { available: true, display_revision: 'generation:0', fingerprint: 'source', min_z: 0, max_z: 0 }
const publish = (z) => display.update({ ...meta, display_revision: `generation:${z}`, max_z: z })
const leaf = () => Object.values(map._layers).find((layer) => layer instanceof L.TileLayer)
const load = (z) => current(z).forEach((tile) => { tile.complete = true; tile.fire('load') })
display.update({ available: false, state: 'preparing' })
assert.equal(pane.children.length, 0, '准备时不调用旧视口PNG')
publish(0)
const overview = image()
assert.equal(overview.src, '/api/maps/island/tiles/0/0/0?v=generation')
assert.deepEqual(overview.style.width, '609px', '粗底已用 0.25 倍世界投影')
overview.fire('load')
assert.deepEqual(states, ['ready'])
publish(1)
const firstGrid = grid()
assert.equal(leaf().getTileSize().x, 512)
assert.equal(leaf().options.keepBuffer, 1)
assert.equal(leaf().options.updateWhenZooming, false)
assert.equal(current(1).length, 0, '低倍不预请求细瓦片')
map.setZoom(0.5)
assert.equal(current(1).length, 4)
load(1)
const first = current(1)[0]
map.setZoom(0.75)
assert(current(1).includes(first), '小数缩放不会剔除或重建同层瓦片')
publish(2)
assert(current(1).includes(first), '未达到新层视图倍率时不重新取图')
assert.equal(grid(), firstGrid)
assert.equal(image(), overview)
map.setZoom(4)
load(2)
let z2 = current(2)[0]
assert(z2.src.endsWith('?v=generation'))
publish(3)
assert(current(2).includes(z2), '同代升级时保留已就绪的父瓦片')
load(3)
map.setZoom(3.75)
publish(4)
assert.equal(grid(), firstGrid)
assert.equal(image(), overview)
const trueFine = current(4)
assert(trueFine.length > 0 && trueFine.every((tile) => /\/tiles\/4\/\d+\/\d+\?v=generation$/.test(tile.src)), 'z4 请求真瓦片，且 URL 没有层级版本')
assert.equal(leaf()._tileZoom, 4, '热更新按 Leaflet 整数瓦片级选择而非请求小数')
const broken = trueFine[0]
const originalSrc = broken.src
const originalTimer = globalThis.setTimeout
const originalClear = globalThis.clearTimeout
const timers = new Map()
let nextTimer = 0
globalThis.setTimeout = (fn, delay) => { timers.set(++nextTimer, { fn, delay }); return nextTimer }
globalThis.clearTimeout = (id) => { timers.delete(id) }
const retry = (delay) => {
  const [id, entry] = [...timers].find(([, timer]) => timer.delay === delay) ?? []
  assert(entry, `缺 ${delay}ms 有界重试`)
  timers.delete(id)
  entry.fn()
}
broken.fire('error')
retry(500)
assert.equal(broken.src, originalSrc)
broken.fire('error')
retry(1000)
broken.fire('error')
assert.equal([...timers.values()].filter(({ delay }) => delay >= 500).length, 0, '坏瓦片不会无限重试')
assert(!broken.classList.contains('leaflet-tile-loaded'))
assert.equal(image(), overview, '失败仍保留粗底')
assert.equal(grid(), firstGrid, '单片失败不拆整层')
trueFine.at(-1).complete = true
trueFine.at(-1).fire('load')
assert(trueFine.at(-1).classList.contains('leaflet-tile-loaded'), '失败不影响相邻正常真瓦片')
const retrying = trueFine[1]
retrying.fire('error')
assert([...timers.values()].some(({ delay }) => delay === 500))
display.update({ ...meta, available: false, state: 'preparing' })
assert.equal(image(), overview, '同源同代元数据未就绪不清除粗底')
display.update({ available: false, state: 'preparing', revision: 'geometry-only' })
assert.equal(image(), overview, '缺显示代号时不能误用几何 revision 清除保底')
display.update({ ...meta, display_revision: 'new:0', fingerprint: 'changed' })
assert.equal(pane.children.length, 1)
assert.notEqual(image(), overview)
assert.equal(image().src, '/api/maps/island/tiles/0/0/0?v=new')
assert.deepEqual(states, ['ready', 'loading'])
assert.equal([...timers.values()].filter(({ delay }) => delay >= 500).length, 0, '换代取消旧层重试')
image().fire('error')
retry(500)
image().fire('error')
retry(1000)
image().fire('error')
assert.deepEqual(states, ['ready', 'loading', 'failed'], '粗底重试耗尽不能继续假报正在加载')
display.remove()
assert.equal(pane.children.length, 0)
globalThis.setTimeout = originalTimer
globalThis.clearTimeout = originalClear

let zoomAnimations = 0
map.on('zoomanim', () => zoomAnimations++)
map.flyTo([32, 64], 2.75, { animate: true })
assert.equal(map.getZoom(), 2.75, '点击定位立即结束，不走独立 flyTo 动画')
assert.equal(map.getCenter().distanceTo([32, 64]), 0)
map.flyToBounds(bounds, { padding: [24, 24], animate: true })
assert.equal(map.getZoom(), 0, '归位按即时世界坐标完成')
assert.equal(zoomAnimations, 0)
map.remove()

const construction = view.slice(view.indexOf('// ── 创建 / 销毁'), view.indexOf('const refreshCycle'))
assert(!construction.includes('tiles.available,'), '地图构造 effect 不依赖瓦片可用层级')
assert(!construction.includes('addViewportImage'), '不再为每视口请求PNG')
assert.match(construction, /zoomAnimation: false/)
assert.match(construction, /zoomSnap: 0\.25/)
assert.match(construction, /map\.fitBounds[^\n]*animate: false[\s\S]*setViewportReady\(true\)[\s\S]*if \(viewportReady && tiles\)/)
assert(!view.includes('!tiles.data || !geometry.data'), '几何可以先于底图元数据显示')
const queries = await script('../src/lib/queries.ts')
assert.match(queries.slice(queries.indexOf('export function useTiles'), queries.indexOf('export const useMapManagement')), /refetchInterval/)

let tiles = []
globalThis.document.querySelector = () => ({
  getBoundingClientRect: () => ({ left: 0, top: 0, right: 1440, bottom: 900 }),
  querySelectorAll: () => tiles,
})
const tile = (z, x, y, world) => ({
  src: `http://127.0.0.1/api/maps/forest/tiles/${z}/${x}/${y}?v=generation`,
  complete: true, naturalWidth: 512, naturalHeight: 512,
  getBoundingClientRect: () => ({ left: world.x + x*world.width/(2**z),
    top: world.y + y*world.height/(2**z), width: world.width/(2**z), height: world.height/(2**z),
    right: world.x+(x+1)*world.width/(2**z), bottom: world.y+(y+1)*world.height/(2**z) }),
})
const world = { x: -385, y: -298, width: 4096, height: 4096 }
for (const z of [0, 1, 2, 3, 4]) {
  tiles = [tile(z, Math.floor(-world.x/(world.width/(2**z))), Math.floor(-world.y/(world.height/(2**z))), world)]
  const value = readDisplayTileRect('forest')
  assert.deepEqual([value.x,value.y,value.width,value.height], [world.x,world.y,world.width,world.height])
}
tiles = [tile(0,0,0,world),tile(4, 2, 2, world),tile(4,3,2,world),tile(3,1,1,world)]
assert.equal(readDisplayTileRect('forest').width, 4096, '不同 native 层仍恢复同世界比例')
assert.equal(readDisplayTileRect('forest').z, 4, '常驻粗底不冒充最高可见细层')
assert.equal(readDisplayTileRect('island'), null, '不能接受别图瓦片')
tiles.push(tile(4,2,2,{...world,width:8192}))
assert.equal(readDisplayTileRect('forest'), null, '层不一致不能伪造坐标证据')
const nameFlow = await script('./name-label-flows.mjs')
assert.match(nameFlow, /const zoomNames = async \(mid = 'forest'\)/)
assert.match(nameFlow, /mapDisplayRect\(page, mid\)/)
assert.match(nameFlow, /selectMap\('验收甲地图'\)\s+await zoomNames\('island'\)/)
assert.match(nameFlow, /image\.width >= 512 \* 8 - 1/, '保留真实世界投影倍率门')
console.log('地图底图回归通过：Leaflet 小数缩放、同代连续热更新、z4 真瓦片、失败与换代、世界坐标')
