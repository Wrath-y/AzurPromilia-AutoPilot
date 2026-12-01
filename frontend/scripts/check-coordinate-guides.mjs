import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/features/map/coordinate-guides.ts', import.meta.url), 'utf8')
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const { guidePlan, niceGridStep, coordinateLabel, guidePixelRatio, paintCoordinateGuides } = await import(
  `data:text/javascript;base64,${Buffer.from(output).toString('base64')}`
)
const view = { minX: -1000, maxX: 1000, minY: -1000, maxY: 1000 }
let checks = 0
const check = (value, message) => {
  assert(value, message)
  checks++
}
for (const [raw, expected] of [
  [0.01, 0.01],
  [1.2, 2],
  [23, 50],
  [96, 100],
  [201, 500],
  [1001, 2000],
])
  check(niceGridStep(raw) === expected, '1/2/5间距选择')
for (const raw of [0, -1, NaN, Infinity]) check(niceGridStep(raw) === 0, '拒绝无效间距')
const plan = guidePlan([400, 200], view, [2, 4])
assert.deepEqual(plan.bounds, { minX: -200, maxX: 200, minY: -100, maxY: 100 })
checks++
check(plan.step === 50 && plan.origin, '非方形世界仍使用统一世界单位与中心原点')
check(plan.xs.includes(0) && plan.ys.includes(0), '网格对齐世界零点')
const offset = guidePlan([400, 200], { minX: 50, maxX: 150, minY: 20, maxY: 80 }, [2, 4])
check(!offset.origin && offset.xs.every((x) => x >= 50 && x <= 150), '平移后不把原点移到视口中心')
check(
  guidePlan([400, 200], { minX: 300, maxX: 500, minY: 0, maxY: 100 }, [2, 2]).bounds === null,
  '视口在世界外不画参考',
)
for (const args of [
  [[0, 1], view, [1, 1]],
  [[400, 200], view, [0, 1]],
  [[400, 200], { ...view, minX: NaN }, [1, 1]],
  [[400, 200], { minX: 1, maxX: -1, minY: 0, maxY: 1 }, [1, 1]],
])
  check(guidePlan(...args).bounds === null, '无效几何不画')
for (const scale of [0.0001, 0.01, 0.1, 1, 10, 1e5]) {
  const grid = guidePlan([1e9, 1e9], { minX: -5e8, maxX: 5e8, minY: -5e8, maxY: 5e8 }, [scale, scale])
  check(grid.xs.length <= 64 && grid.ys.length <= 64, '密度与迭代数量有界')
  check(grid.xs.every(Number.isFinite) && grid.ys.every(Number.isFinite), '极端缩放不产生无穷坐标')
}
check(coordinateLabel(-0) === '0', '不显示负零')
check(coordinateLabel(1e-5) === '0.00001', '小坐标精度保留')
for (const [w, h, dpr] of [
  [1440, 900, 2],
  [8000, 4000, 4],
  [1e12, 1, 2],
  [1, 1e12, 2],
]) {
  const ratio = guidePixelRatio(w, h, dpr)
  const width = Math.max(1, Math.floor(w * ratio)),
    height = Math.max(1, Math.floor(h * ratio))
  check(width * height <= 8_000_000 && width <= 16384 && height <= 16384, '高DPI/长窄视口像素与尺寸预算')
}
console.log(`坐标辅助纯逻辑：${checks}项通过（零点、非方形、裁剪、间距、精度与绘制预算）`)

const landmarkCode = ts.transpileModule(
  await readFile(new URL('../src/features/map/landmarks.ts', import.meta.url), 'utf8'),
  {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  },
).outputText
const { landmarkPalette, bindLandmarkKeys } = await import(
  `data:text/javascript;base64,${Buffer.from(landmarkCode).toString('base64')}`
)
check(
  landmarkPalette('teleport').separator === '#ffffff' && landmarkPalette('boss').separator === '#ffffff',
  '两类目录符号保留白环',
)
check(landmarkPalette('teleport').core !== landmarkPalette('boss').core, 'TP与Boss的芯色不同')
const controllerCode = ts
  .transpileModule(await readFile(new URL('../src/features/map/controller.ts', import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  })
  .outputText.replace(/import\.meta\.env\.DEV/g, 'false')
const { mapController } = await import(`data:text/javascript;base64,${Buffer.from(controllerCode).toString('base64')}`)
const oldDocument = globalThis.document
try {
  globalThis.document = { documentElement: { dataset: { motion: 'reduced' } } }
  const calls = []
  const map = { getZoom: () => 2, flyTo: (...args) => calls.push(args), flyToBounds: (...args) => calls.push(args) }
  mapController.attach(map, 'world')
  mapController.flyTo(20, 10)
  mapController.fitWorld()
  mapController.fitPoints([
    [1, 2],
    [3, 4],
  ])
  check(
    calls.every((args) => args.at(-1).animate === false && args.at(-1).duration === 0),
    '减少动画时显式禁用Leaflet动画，不让0时长退回默认动画',
  )
  assert.deepEqual(calls[0][0], [10, 20])
  checks++
  mapController.detach(map)
} finally {
  if (oldDocument === undefined) delete globalThis.document
  else globalThis.document = oldDocument
}
console.log(`地图辅助语义：共${checks}项断言通过，含同心符号与减少动画`)

const labels = []
const noop = () => {}
const context = {
  setTransform: noop,
  clearRect: noop,
  save: noop,
  beginPath: noop,
  rect: noop,
  clip: noop,
  moveTo: noop,
  lineTo: noop,
  stroke: noop,
  strokeText: noop,
  restore: noop,
  fillText: (text, x, y) => labels.push({ text, x, y }),
}
const canvas = { width: 500, height: 500, getContext: () => context }
paintCoordinateGuides(
  canvas,
  guidePlan([400, 400], { minX: -200, maxX: 200, minY: -200, maxY: 200 }, [1, 1]),
  (x, y) => ({ x: x + 250, y: 250 - y }),
  500,
  500,
  { grid: true, origin: false, ratio: 1, palette: { grid: '#94a3b8', origin: '#e2e8f0', outline: '#0a1425' } },
)
check(labels.length === 6 && labels.every((label) => !label.text.includes('200')), '边缘标签不截半或在角落重复重叠')
check(
  labels.every((label) => label.x > 50 && label.x < 450 && label.y > 50 && label.y < 450),
  '标注留在可读绘制区域',
)
console.log(`坐标辅助最终共${checks}项断言通过`)

const target = new EventTarget()
let activated = 0
const unbind = bindLandmarkKeys(target, () => activated++)
const key = (value, repeat = false) => {
  const event = new Event('keydown', { cancelable: true })
  Object.defineProperties(event, { key: { value }, repeat: { value: repeat } })
  target.dispatchEvent(event)
  return event.defaultPrevented
}
check(key('Enter') && activated === 1, 'Enter激活真实目录动作')
check(key(' ') && activated === 2, '空格激活且阻止页面滚动')
check(key('Enter', true) && activated === 2, '按键重复不重复打开详情')
check(!key('ArrowDown') && activated === 2, '不拦截其他键')
unbind()
check(!key('Enter') && activated === 2, '卸载后移除键盘监听')
console.log(`地图辅助总计${checks}项断言通过`)
