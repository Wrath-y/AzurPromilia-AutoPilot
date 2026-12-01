import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import vm from 'node:vm'
import ts from 'typescript'

async function load(file, modules = {}, globals = {}) {
  const output = ts.transpileModule(await readFile(new URL(file, import.meta.url), 'utf8'), {
    fileName: file,
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
  }).outputText
  const exports = {}
  vm.runInNewContext(output, { exports, ...globals, require(name) {
    assert.ok(Object.hasOwn(modules, name), `未替换的依赖：${name}`)
    return modules[name]
  } })
  return exports
}
const plain = (value) => JSON.parse(JSON.stringify(value))
let checks = 0
const check = (value, message) => { assert.ok(value, message); checks++ }
const equal = (actual, expected) => { assert.deepEqual(plain(actual), expected); checks++ }
const catalogHelpers = await load('../src/features/discoveries/fixed-egg-catalog.ts')
const { fixedEggSites, fixedEggPoint, fixedSiteAssociationText } = catalogHelpers
const site = { site_id: 'nest-a', name: '水边巢穴', position: [120.5, -80.25], source_id: 42 }
const catalog = { status: 'ready', coverage: 'source_snapshot_not_exhaustive', source_url: 'https://ap-map.csxylic.com/', egg_sites: [site] }
check(fixedEggSites(catalog) === catalog.egg_sites, '只读目录保留引用供独立图层更新')
for (const value of [undefined, { ...catalog, status: 'missing' }, { ...catalog, status: 'invalid' },
  { ...catalog, coverage: 'complete' }, { ...catalog, egg_sites: [site, site] },
  ...[[NaN, 0], [0, Infinity], ['1', 0], [1, 2, 3], [1e20, 0]].map((position) => ({ ...catalog, egg_sites: [{ ...site, position }] }))]) {
  equal(fixedEggSites(value), [])
}
for (const count of [54, 56]) {
  const rows = Array.from({ length: count }, (_, index) => ({ ...site, site_id: `nest-${index}` }))
  equal(fixedEggSites({ ...catalog, egg_sites: rows }).length, count)
}
const point = fixedEggPoint('island', site, catalog.source_url)
equal([point.kind, point.mapId, point.x, point.y], ['egg-site', 'island', 120.5, -80.25])
check(point.details.记录性质.includes('非本轮发现或实测'), '目录详情不冒称实测')
check(!('position_allowed' in point), '目录不合成正式发现')
for (const status of ['associated', 'ambiguous', 'unmatched', 'unlocated', 'bearing_candidates']) {
  const association = { kind: 'catalog_association', status, site_id: 'nest-a', catalog_position: [777, 888], measurement: false, reason: 'PRIVATE' }
  const before = JSON.stringify(association)
  const label = fixedSiteAssociationText(association)
  check(typeof label === 'string' && !label.includes('PRIVATE') && !label.includes('777'), '只解释白名单状态')
  equal(JSON.stringify(association), before)
}
for (const value of [null, { status: 'associated' }, { kind: 'measurement', status: 'associated' }, { kind: 'catalog_association', status: 'future' }])
  equal(fixedSiteAssociationText(value), null)
equal(fixedSiteAssociationText({ kind: 'catalog_association', status: 'associated', fixed_site_id: 'special-site-a' }),
  '服务端关联到来源目录站点 special-site-a；目录关联推测，坐标来自固定站点目录，不是实测坐标。')
const refresh = await load('../src/lib/refresh-cycle.ts')
const { located } = await load('../src/features/map/data.ts', { '@/lib/refresh-cycle': refresh })
check(!located({ position: null, position_allowed: false, raw_record: { fixed_site_association: { status: 'associated', catalog_position: [120, -80] } } }), '目录关联不能解锁正式发现坐标')
for (const position of [null, [120, -80]]) {
  check(!located({ position, position_allowed: false, position_source: 'fixed_site_catalog', coordinate_status: 'catalog_associated',
    raw_record: { fixed_site_association: { catalog_position: [777, 888] } } }), '关联标识不能绕过服务端position_allowed')
}
check(located({ position: [120, -80], position_allowed: true, position_source: 'fixed_site_catalog',
  coordinate_status: 'catalog_associated' }), '服务端允许的目录关联position沿原门控显示')

const jsx = (type, props) => ({ type, props: props ?? {} })
const jsxModule = { jsx, jsxs: jsx, Fragment: 'fragment' }
const nodes = (node) => !node || typeof node !== 'object' ? [] : Array.isArray(node)
  ? node.flatMap(nodes) : [node, ...nodes(node.props?.children)]
const text = (node) => node == null || typeof node === 'boolean' ? '' : Array.isArray(node)
  ? node.map(text).join('') : typeof node === 'object' ? text(node.props?.children) : String(node)
const evidenceHelpers = await load('../src/features/discoveries/evidence.ts')
const evidenceFlights = []
const { DiscoveryEvidence } = await load('../src/features/discoveries/DiscoveryEvidence.tsx', {
  react: { useState: (value) => [value, () => {}] }, 'react/jsx-runtime': jsxModule,
  '@/components/ui/button': { Button: 'Button' }, '@/components/ui/select': { Select: 'Select' },
  '@/features/map/data': { located }, '@/features/map/controller': { mapController: { flyTo: (...args) => evidenceFlights.push(args) } },
  './EvidenceImage': { EvidenceImage: 'EvidenceImage' }, './evidence': evidenceHelpers, './fixed-egg-catalog': catalogHelpers,
})
for (const kind of ['sightings', 'eggs']) for (const allowed of [true, false]) {
  const record = { id: 'found-a', ref: 'run:0:a', run_id: 'run', map_id: 'island', observations: 2,
    position: allowed ? [120, -80] : null, position_allowed: allowed,
    position_source: 'fixed_site_catalog', coordinate_status: 'catalog_associated',
    fixed_site_id: 'site-a', fixed_site_label: '固定站点A', catalog_fingerprint: 'catalog-v1',
    raw_record: { fixed_site_association: { kind: 'catalog_association', status: 'associated', catalog_position: [777, 888] } } }
  const before = JSON.stringify(record)
  const detail = DiscoveryEvidence({ target: { item: record, kind, excluded: false }, records: [record],
    runs: [], onVisit() {}, onCopy: async () => {}, onHide() {}, pending: false })
  check(text(detail).includes('目录关联推测，坐标来自固定站点目录'), '两类发现详情均声明目录关联')
  const fields = nodes(detail).filter((node) => Array.isArray(node.props?.rows)).flatMap((node) => node.props.rows)
  const status = fields.find(([label]) => label === '坐标状态')[1]
  check(allowed ? status.includes('非实测') : status.includes('未定位'), '目录坐标不冒称自动实测门控')
  equal(fields.find(([label]) => label === '站点ID')[1], 'site-a')
  equal(fields.find(([label]) => label === '关联站点')[1], '固定站点A')
  equal(fields.find(([label]) => label === '目录指纹')[1], 'catalog-v1')
  const visitMember = nodes(detail).find((node) => node.type === 'Button' && text(node) === '定位此成员')
  equal(visitMember.props.disabled, !allowed)
  visitMember.props.onClick()
  equal(JSON.stringify(record), before)
}
equal(evidenceFlights, [[120, -80], [120, -80]])
let expanded = false
const selectedPoints = [], flights = [], follow = []
const ui = { mapId: 'island', selectMapPoint: (value) => selectedPoints.push(value), setFollowPlayer: (value) => follow.push(value) }
const { FixedEggCatalogSection } = await load('../src/features/discoveries/FixedEggCatalogSection.tsx', {
  react: { useState: () => [expanded, (value) => { expanded = value }] }, 'react/jsx-runtime': jsxModule,
  '@/components/shell/Panel': { Section: 'Section' }, '@/components/ui/button': { Button: 'Button' },
  '@/features/map/controller': { mapController: { flyTo: (...args) => flights.push(args) } },
  '@/stores/ui': { useUi: { getState: () => ui } }, './fixed-egg-catalog': catalogHelpers,
})
const props = { mid: 'island', catalog, loading: false, failed: false }
let tree = FixedEggCatalogSection(props)
check(text(tree).includes('已知蛋巢穴 · 1个参考点'), '独立标题只计目录')
check(!nodes(tree).some((node) => node.type === 'Button'), '默认折叠不挂载完整列表')
nodes(tree).find((node) => node.type === 'details').props.onToggle({ currentTarget: { open: true } })
tree = FixedEggCatalogSection(props)
check(text(tree).includes('非本轮发现或实测'), '展开有来源语义')
const visit = nodes(tree).find((node) => node.type === 'Button')
visit.props.onClick()
equal(flights, [[120.5, -80.25]])
equal(follow, [false])
equal(selectedPoints[0].kind, 'egg-site')
ui.mapId = 'other'
visit.props.onClick()
equal(flights.length, 1)
for (const [value, phrase] of [[undefined, '当前后端尚未提供'], [{ ...catalog, status: 'missing' }, '没有巢穴参考表'], [{ ...catalog, status: 'invalid' }, '来源目录无效']]) {
  const unavailable = FixedEggCatalogSection({ ...props, catalog: value })
  check(text(unavailable).includes(phrase), '缺失与无效目录有明确状态')
  check(!nodes(unavailable).some((node) => node.type === 'Button'), '未就绪目录不可定位')
}
check(text(FixedEggCatalogSection({ ...props, failed: true })).includes('上次读取'), '失败缓存标明历史读取')

const elements = []
const document = { createElement(tag) {
  const listeners = new Map()
  const element = { tag, style: {}, attributes: {}, textContent: '', className: '', listeners,
    setAttribute(key, value) { this.attributes[key] = value },
    addEventListener(key, fn) { listeners.set(key, fn) },
    removeEventListener(key, fn) { if (listeners.get(key) === fn) listeners.delete(key) },
  }
  elements.push(element)
  return element
} }
const L = {
  latLng: (lat, lng) => ({ lat, lng }), divIcon: (options) => options,
  marker(position, options) {
    const handlers = new Map()
    const element = document.createElement('div')
    return { position, options, handlers, element,
      on(name, fn) { handlers.set(name, fn); return this },
      bindTooltip(value) { this.tooltip = value; return this },
      getElement() { return element },
      addTo(group) { group.layers.push(this); handlers.get('add')?.(); return this },
    }
  },
}
const crs = await load('../src/features/map/crs.ts', { leaflet: { default: L } })
const landmarks = await load('../src/features/map/landmarks.ts')
const { drawFixedEggCatalog } = await load('../src/features/map/fixed-egg-markers.ts', {
  leaflet: { default: L }, './crs': crs, './landmarks': landmarks,
  '@/features/discoveries/fixed-egg-catalog': catalogHelpers,
}, { document })
const inspected = []
const group = { layers: [], clearLayers() { this.layers.forEach((marker) => marker.handlers.get('remove')?.()); this.layers = [] } }
const clear = drawFixedEggCatalog(group, 'island', catalog, 'gold', (value) => inspected.push(value))
equal(group.layers.length, 1)
const marker = group.layers[0]
equal(marker.position, { lat: -80.25, lng: 120.5 })
check(marker.options.icon.html.className.includes('border-dashed') && marker.options.icon.html.className.includes('bg-transparent'), '参考标记为空心虚线')
check(marker.tooltip.textContent.includes(catalog.source_url) && marker.tooltip.textContent.includes('非本轮发现或实测'), 'hover含来源与非实测说明')
check(marker.element.attributes['aria-label'].includes('巢穴参考'), '键盘标记有名称')
marker.handlers.get('click')()
equal(inspected[0].kind, 'egg-site')
const key = { key: 'Enter', repeat: false, preventDefault() {}, stopPropagation() {} }
marker.element.listeners.get('keydown')(key)
equal(inspected.length, 2)
marker.element.listeners.get('keydown')({ ...key, repeat: true })
equal(inspected.length, 2)
marker.handlers.get('remove')()
equal(marker.element.listeners.size, 0)
marker.handlers.get('add')()
equal(marker.element.listeners.size, 1)
clear()
equal(group.layers.length, 0)
equal(marker.element.listeners.size, 0)
drawFixedEggCatalog(group, 'other', { ...catalog, status: 'invalid' }, 'gold', () => assert.fail())
equal(group.layers.length, 0)
const unsafe = { ...catalog, egg_sites: [{ ...site, name: '<img src=x onerror=alert(1)>' }] }
drawFixedEggCatalog(group, 'other', unsafe, 'gold', () => {})
check(group.layers[0].tooltip.textContent.includes('<img'), '目录名称仅写textContent')
check(!('innerHTML' in group.layers[0].tooltip), '不解释来源目录HTML')
group.clearLayers()

const view = await readFile(new URL('../src/features/map/MapView.tsx', import.meta.url), 'utf8')
check(view.includes("key === 'eggCatalog' ? 'eggs' : key"), '参考目录复用原蛋图层开关')
check(!view.includes('return drawFixedEggCatalog'), '用户要求地图不默认绘制蛋巢穴参考点')
check(view.includes('if (!isLoc) continue'), '正式发现位置门控保留，不用玩家位置补点')
const panel = await readFile(new URL('../src/features/discoveries/DiscoveriesPanel.tsx', import.meta.url), 'utf8')
check(panel.includes('<FixedEggCatalogSection'), '发现页接入独立参考目录')
check(!panel.slice(panel.indexOf('const entries'), panel.indexOf('const excluded')).includes('catalog'), '目录不混入entries')
check(panel.includes("['已定位蛋组', eggs.data?.located_count ?? 0]"), '正式蛋统计保留服务端口径')
check(panel.includes('<TrialDiscoverySection'), 'P1试验发现保留')
console.log(`巢穴参考目录：${checks}项通过（兼容、目录隔离、关联文案、点选、键盘与图层清理）`)
