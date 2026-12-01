import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import vm from 'node:vm'
import { createElement, Children, isValidElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'

// 浅渲染实际工作台；标签渲染为真实HTML，验证普通与录制库隔离及新增菜单入口。
const require = createRequire(import.meta.url)
async function load(file, mocks = {}) {
  const source = await readFile(new URL(`../src/${file}`, import.meta.url), 'utf8')
  const js = ts.transpileModule(source, { fileName: file, compilerOptions: {
    target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX,
  } }).outputText
  const exports = {}
  vm.runInNewContext(js, { exports, require: id => {
    if (Object.hasOwn(mocks, id)) return mocks[id]
    if (id.startsWith('@/') || id.startsWith('./')) return {}
    return require(id)
  } })
  return exports
}
const utils = await load('lib/utils.ts')
const departure = await load('lib/route-departure.ts')
const badges = await load('features/routes/RecordedRouteBadge.tsx', {
  '@/lib/route-departure': departure, '@/components/ui/badge': await load('components/ui/badge.tsx', { '@/lib/utils': utils }),
})
const routes = [
  { id: 'custom-copy', name: '同名', follow_mode: 'recorded_path' },
  { id: 'rec-0123456789ab-all', name: '同名' },
  { id: 'rec-0123456789ab-2', name: '已改名' },
  { id: 'rec-not-a-recording', name: '录制路线' },
  { id: 'r-12345678', name: '同名', input_track: {} },
  { id: 'r-abcdef12', name: '同名', input_track: {}, recorded_edit: { version: 1, source_digest: 'server', spans: [] } },
].map(r => Object.freeze({ ...r, waypoints: Object.freeze([]) }))
const ids = routes.map(r => r.id), empty = () => ({})
const useStore = () => ({ data: { readonly: false, route_store: { routes } } })
const queries = { useRoutes: useStore, useViewer: useStore, useRouteWrite: empty, useGeometry: empty,
  useRouteCheck: empty, useRouteImport: empty, useRecordedEdit: empty, useRecordedFollowPending: () => false,
  useRecordedVerticalPending: () => false,
  useHealth: () => ({ data: { readonly: false } }), useMapReadiness: () => ({ ready: true }),
  useConfigItem: () => ({ key: '巡航航线', options: ids, value: [ids[1]] }), useConfigSchema: empty,
  useConfigSet: () => ({ mutate: ({ key, value }) => { assert.equal(key, '巡航航线'); assert.deepEqual(value([ids[1]]), [ids[0], ids[1]]) } }),
}
const common = { '@/lib/queries': queries, '@/lib/utils': utils, '@/stores/ui': { useUi: () => ({}) } }
let route, routeMode = 'edit'
const followAction = 'recorded-follow-action', trackEditor = 'recorded-track-editor'
const { RoutesPanel } = await load('features/routes/RoutesPanel.tsx', { ...common,
  './RecordedRouteBadge': badges, './RecordedFollowAction': { RecordedFollowAction: followAction },
  './RecordedTrackEditor': { RecordedTrackEditor: trackEditor },
  '@/lib/route-departure': departure, '@/components/ui/select': { Select: 'select' },
  '@/stores/routeDraft': { numericProblems: () => [], useRouteDraft: () => ({ route, numericEdits: {}, history: [], future: [], anyDirty: () => false }) },
  '@/stores/engine': { useEngine: selector => selector({ snapshot: {} }) }, '@/lib/patrol-state': { isTaskActive: () => false },
  '@/stores/ui': { useUi: selector => selector({ mapId: 'mock', routeMode, lastRoutes: {} }) },
})
const { RouteList } = await load('features/patrol/RouteList.tsx', { ...common,
  '@/features/routes/RecordedRouteBadge': badges, '@/components/ui/checkbox': { Checkbox: 'checkbox' },
})
function shallow(Component, props = {}) {
  let tree
  function Capture() { tree = Component({ locked: false, ...props }); return null }
  renderToStaticMarkup(createElement(Capture))
  return tree
}
function nodes(root) {
  if (!isValidElement(root)) return []
  return [root, ...Children.toArray(root.props.children).filter(isValidElement).flatMap(nodes)]
}
const pill = markup => markup.match(/<span class="[^"]*rounded-full[^"]*">([^<]+)<\/span>/)?.[1]
const expected = ['录制线路', '录制线路', '录制线路', '普通线路', '录制线路', '录制线路']
const draft = Object.freeze({ ...routes[0], id: 'r-unsaved', name: '草稿甲' })
for (route of [...routes, draft, null]) {
  routeMode = route && departure.isRecordedRoute(route) ? 'record' : 'edit'
  const tree = nodes(shallow(RoutesPanel)), panel = tree.find(node => node.props.title === (routeMode === 'record' ? '录制编辑' : '线路编辑'))
  assert.equal(pill(renderToStaticMarkup(panel.props.subtitle)), route === draft ? '录制线路' : expected[routes.indexOf(route)])
  const select = tree.find(node => node.props['aria-label'] === (routeMode === 'record' ? '录制线路库' : '普通线路库'))
  assert.equal(select.props.value, route?.id ?? '')
  const filtered = routes.filter(r => departure.isRecordedRoute(r) === (routeMode === 'record'))
  assert.deepEqual(Array.from(select.props.options, o => o.value), [...filtered.map(r => r.id), ...(route === draft ? [draft.id] : [])])
  const actions = nodes(panel.props.actions)
  assert.ok(actions.some(node => node.props['aria-label'] === '新建线路'))
  assert.ok(actions.some(node => node.props['aria-label'] === '线路更多操作'))
  assert.ok(!tree.some(node => node.props['aria-label'] === '仅选此线巡航'))
  assert.ok(!tree.some(node => node.type === followAction), '工作台不再启动跟飞')
  if (route?.input_track) assert.ok(tree.some(node => node.type === trackEditor), '保留录制编辑器')
}
const following = shallow(RouteList, { following: true })
assert.equal(following.props.aside, false, '跟飞不提供全选/全库')
assert.equal(nodes(following).filter(node => node.type === 'label').length, routes.length, '仍使用同一列表')
const rows = nodes(shallow(RouteList)).filter(node => node.type === 'label')
assert.equal(rows.length, routes.length)
for (const [i, row] of rows.entries()) {
  const elements = nodes(row), badge = elements.find(node => node.type === badges.RecordedRouteBadge)
  assert.equal(pill(renderToStaticMarkup(badge)), expected[i])
  const checkbox = elements.find(node => node.type === 'checkbox')
  assert.equal(checkbox.props.checked, i === 1)
  if (i === 0) checkbox.props.onCheckedChange(true)
}
console.log('录制标签：raw宏/编辑后跟线、普通与录制库隔离、＋/管理独立入口及巡航原ID选择通过。')
