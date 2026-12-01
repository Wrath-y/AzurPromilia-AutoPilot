import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/features/map/habitat-species.ts', import.meta.url), 'utf8')
const output = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText
const { probabilityText, habitatForSpawn, selectedPortrait, displaySpawns } = await import(`data:text/javascript;base64,${Buffer.from(output).toString('base64')}`)
const site = { habitat_id: 'h1', position: [1, 2], site_ids: ['a', 'b'], max_population: 3, species: [
  { species_id: 'one', name: '甲', portrait_key: 'tex_icon_pet_1_1', probability_percent: 25 },
  { species_id: 'two', name: '乙', portrait_key: 'tex_icon_pet_2_1', probability_percent: 75 },
] }
const geometry = { habitat_catalog: { habitats: [site] }, spawns: [
  { point_id: 'old1', x: 1, y: 2, habitat: site }, { point_id: 'old2', x: 1, y: 2, habitat: site },
  { point_id: 'independent', x: 9, y: 9 },
] }
assert.equal(probabilityText(null), '概率未知')
assert.equal(probabilityText(0), '0%')
assert.equal(probabilityText(75), '75%')
assert.equal(probabilityText(101), '概率未知')
assert.equal(selectedPortrait(site, []), undefined, '默认不加载地图头像')
assert.equal(selectedPortrait(site, ['two']).name, '乙')
assert.equal(displaySpawns(geometry).length, 2, '同址物种一个展示点，导航点数组不改')
assert.equal(geometry.spawns.length, 3)
assert.equal(habitatForSpawn({ x: 1, y: 2 }, geometry).habitat_id, 'h1')
assert.equal(habitatForSpawn({ x: 1, y: 2 }, { habitat_catalog: { habitats: [site, { ...site, habitat_id: 'other' }] } }), undefined)
const overlay = await readFile(new URL('../src/features/map/MapOverlay.tsx', import.meta.url), 'utf8')
assert.match(overlay, /<SpeciesFilters \/>/)
assert.match(overlay, /搜索奇波物种/)
const view = await readFile(new URL('../src/features/map/MapView.tsx', import.meta.url), 'utf8')
assert.match(view, /replacementSites\.has/)
assert.match(view, /if \(!isLoc\) continue/)
assert.doesNotMatch(view, /return drawFixedEggCatalog/)
assert.match(view, /portraitSource\(key === 'eggs' \? 'egg' : 'special'\)/)
console.log('栖息地多物种、未知概率、默认圆点、按需头像、独立巢穴和发现图标合同通过')
