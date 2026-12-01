import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const url = (text) => `data:text/javascript;base64,${Buffer.from(text).toString('base64')}`
const compile = async (file) =>
  ts.transpileModule(await readFile(new URL(file, import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText
const helperUrl = url(await compile('../src/lib/layer-profiles.ts'))
const { MAP_VIEWS, LAYER_GROUPS, resolveLayers, migrateLayers, mapViewFor } = await import(helperUrl)
let checks = 0
const equal = (actual, expected) => {
  assert.deepEqual(actual, expected)
  checks++
}
for (const page of MAP_VIEWS) {
  const values = resolveLayers(page)
  equal(Object.keys(values).length, 16)
  const keys = LAYER_GROUPS[page].flatMap((group) => group.keys)
  equal(new Set(keys).size, 16)
  equal(keys.length, 16)
  equal(
    keys.every((key) => key in values),
    true,
  )
}
equal(resolveLayers('discoveries').sightings, true)
equal(resolveLayers('discoveries').coverage, false)
equal(resolveLayers('routes').estimated, false)
equal(resolveLayers('routes').planned, true)
equal(resolveLayers('history').visited, false)
equal(resolveLayers('patrol').coverage, true)
equal(mapViewFor('settings', 'routes'), 'routes')
const migrated = migrateLayers({ page: 'history', layers: { eggs: true, names: false } })
equal(migrated.layerProfiles, { history: { eggs: true, names: false } })
equal(resolveLayers('patrol').eggs, true)
equal(migrateLayers(null).layerProfiles, { patrol: {} })
const fakeCreate = url(
  `export const create=()=>creator=>{let state;const get=()=>state;const set=value=>{state={...state,...(typeof value==='function'?value(state):value)}};state=creator(set,get);const hook=fn=>fn(state);hook.getState=get;hook.setState=set;return hook}`,
)
const fakePersist = url(`export const persist=(creator,options)=>{globalThis.__layerPersist=options;return creator}`)
const guard = url(`export const confirmRouteLeave=()=>globalThis.__allowLayerLeave!==false`)
let source = await compile('../src/stores/ui.ts')
source = source
  .replace(/['"]zustand['"]/g, JSON.stringify(fakeCreate))
  .replace(/['"]zustand\/middleware['"]/g, JSON.stringify(fakePersist))
  .replace(/['"]\.\/routeDraft['"]/g, JSON.stringify(guard))
  .replace(/['"]@\/lib\/layer-profiles['"]/g, JSON.stringify(helperUrl))
const { useUi } = await import(url(source))
const state = () => useUi.getState()
state().initLayers({ diagnostics: false, sightings: true, eggs: true })
state().setLayer('coverage', false)
await state().setPage('discoveries')
equal(state().layers.sightings, true)
state().setLayer('eggs', false)
await state().setPage('routes')
equal(state().layers.coverage, false)
state().setLayer('coverage', true)
await state().setPage('settings')
equal(state().layerProfilePage, 'routes')
equal(state().layers.coverage, true)
await state().setPage('patrol')
equal(state().layers.coverage, false)
state().resetPageLayers()
equal(state().layers.coverage, true)
await state().setPage('discoveries')
equal(state().layers.eggs, false)
await state().setPage('routes')
equal(state().layers.coverage, true)
globalThis.__allowLayerLeave = false
await state().setPage('history')
equal(state().page, 'routes')
equal(state().layers.coverage, true)
await state().selectDiscovery('test')
equal(state().page, 'routes')
globalThis.__allowLayerLeave = true
await state().selectDiscovery('test')
equal(state().page, 'discoveries')
equal(state().layers.eggs, false)
const partial = globalThis.__layerPersist.partialize(state())
equal('layers' in partial, false)
equal(partial.layerProfiles.discoveries.eggs, false)
const reloaded = globalThis.__layerPersist.merge(partial, state())
equal(reloaded.layers.eggs, false)
equal(reloaded.layerProfilePage, 'discoveries')
delete globalThis.__layerPersist
delete globalThis.__allowLayerLeave
console.log(`页面图层：${checks}项通过（默认、分组、独立开关/恢复、旧缓存与草稿离开保护）`)
