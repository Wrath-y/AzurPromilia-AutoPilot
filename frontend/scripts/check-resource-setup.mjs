import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import vm from 'node:vm'
import ts from 'typescript'

// 渲染实际资源面板，只替换React状态/查询/UI边界；不启浏览器、不联网、不调用真实引擎。
const source = await readFile(new URL('../src/features/setup/ResourceSetupPanel.tsx', import.meta.url), 'utf8')
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
}).outputText
let selection = null
let buildKind = 'frozen'
const calls = []
const map = (id, label) => ({ id, label, kind: 'map', required: true, available: true, installed: false,
  size: 1000000, version: 'fixture', source_url: 'https://ap-map.csxylic.com/', license_note: '' })
let data = { readonly: false, busy: false, status: 'idle', error: '', catalog_status: 'ready', hint: '旧运行资源提示不应出现',
  packages: [map('felis', '弗利斯'), map('sprout', '新芽'), { ...map('ocr', 'OCR下载旧按钮'), kind: 'ocr' },
    { ...map('icons', '图标下载旧按钮'), kind: 'icons' }, { ...map('templates', '模板下载旧按钮'), kind: 'templates' }],
  checks: [{ key: 'maps', label: '至少一张地图', available: false, detail: '仅检查本地文件' },
    { key: 'ocr', label: 'OCR旧检查', available: true, detail: '过时的资源准备提示' }], progress: { bytes: 0, total: 0 } }
const modules = {
  react: { useState: () => [selection, (next) => { selection = next }] },
  'react/jsx-runtime': { jsx: (type, props) => ({ type, props }), jsxs: (type, props) => ({ type, props }) },
  'lucide-react': { Download: 'download-icon', RefreshCw: 'refresh-icon', PackageCheck: 'check-icon' },
  '@/components/ui/button': { Button: 'button' },
  '@/components/ui/checkbox': { Checkbox: 'checkbox' },
  '@/lib/queries': {
    useResourceSetup: () => ({ data, error: null, isFetching: false, refetch: () => calls.push('refresh') }),
    useHealth: () => ({ data: { build: { kind: buildKind } } }),
    useAppRestart: () => ({ isPending: false, error: null, mutate: () => calls.push('restart') }),
    useResourceSetupStart: () => ({ isPending: false, error: null, mutate: (ids) => calls.push(ids) }),
    useResourceSetupCancel: () => ({ isPending: false, error: null, mutate: () => calls.push('cancel') }),
  },
}
const exports = {}
vm.runInNewContext(output, { exports, URL, require: (name) => {
  assert.ok(Object.hasOwn(modules, name), `未替换的依赖：${name}`)
  return modules[name]
} })
const render = () => exports.ResourceSetupPanel()
const nodes = (value) => !value || typeof value !== 'object' ? [] : Array.isArray(value)
  ? value.flatMap(nodes) : [value, ...nodes(value.props?.children)]
const text = (value) => value == null || typeof value === 'boolean' ? '' : typeof value !== 'object'
  ? String(value) : Array.isArray(value) ? value.map(text).join('') : text(value.props?.children)
const checkboxes = (tree) => nodes(tree).filter((item) => item.type === 'checkbox')
const button = (tree, label) => nodes(tree).find((item) => item.type === 'button' && text(item).includes(label))

let tree = render()
assert.deepEqual(checkboxes(tree).map((item) => item.props['aria-label']), ['弗利斯', '新芽'])
assert.deepEqual(checkboxes(tree).map((item) => item.props.checked), [true, false])
assert.match(text(tree), /通用模板、图标、OCR 模型.*随包提供/)
assert.match(text(tree), /至少一张地图/)
assert.doesNotMatch(text(tree), /OCR下载旧按钮|图标下载旧按钮|模板下载旧按钮|OCR旧检查|旧运行资源提示/)
assert.match(text(tree), /安装后/)
assert.equal(text(button(tree, '下载所选地图')), '下载所选地图')
button(tree, '下载所选地图').props.onClick()
assert.deepEqual(Array.from(calls.pop()), ['felis'])
checkboxes(tree)[0].props.onCheckedChange(false)
tree = render()
assert.equal(button(tree, '下载所选地图').props.disabled, true)
checkboxes(tree)[1].props.onCheckedChange(true)
tree = render()
button(tree, '下载所选地图').props.onClick()
assert.deepEqual(Array.from(calls.pop()), ['sprout'])

for (const mode of [{ readonly: true }, { busy: true }, { status: 'running' }]) {
  const original = data
  data = { ...data, ...mode }
  tree = render()
  assert.ok(checkboxes(tree).every((item) => item.props.disabled))
  assert.equal(button(tree, '下载所选地图').props.disabled, true)
  if (data.status === 'running') {
    button(tree, '取消').props.onClick()
    assert.equal(calls.pop(), 'cancel')
  }
  data = original
}
for (const [phase, label] of Object.entries({ downloading: '正在下载', retry_wait: '正在重试', assembling: '正在生成地图', verifying: '正在校验', installing: '正在安装' })) {
  data = { ...data, status: 'running', progress: { bytes: 1024, total: 2048, phase } }
  tree = render()
  assert.match(text(tree), new RegExp(label))
  const progress = nodes(tree).find((item) => item.type === 'progress')
  assert.equal(progress.props.value, 1024)
  assert.equal(progress.props.max, 2048)
}
data = { ...data, status: 'running', progress: { bytes: 4096, total: 8192, tiles_completed: 7, tiles_total: 16, tiles_cached: 3, speed_bps: 2048, eta_seconds: 4, packages: { felis: { bytes: 2048, total: 4096, tiles_completed: 4, tiles_total: 8, tiles_cached: 2, phase: 'downloading', status: 'running', source: 'GitHub Release' } } } }
assert.match(text(render()), /已完成 7 \/ 16 块/)
assert.match(text(render()), /已完成 4 \/ 8 块/)
assert.match(text(render()), /复用 3 块/)
assert.match(text(render()), /KiB\/s/)
assert.match(text(render()), /剩余约 4 秒/)
assert.doesNotMatch(text(render()), /\/ 256 块/)
data = { ...data, status: 'idle' }
assert.ok(button(render(), '继续下载'))
data = { ...data, status: 'completed' }
assert.match(text(render()), /退出并重新打开软件后使用，不会自动开始巡航/)
assert.equal(button(render(), '重启软件').props.variant, 'destructive')
button(render(), '重启软件').props.onClick()
assert.equal(calls.pop(), 'restart')
buildKind = 'source'
assert.equal(button(render(), '重启软件'), undefined)
buildKind = 'frozen'
data = { ...data, status: 'idle', checks: [...data.checks, { key: 'templates', available: false }] }
assert.match(text(render()), /随包文件缺失.*重新解压完整安装包/)
console.log('地图下载界面通过：仅两图、单图默认选择、写锁/readonly/取消、四阶段进度、红色destructive重启及随包资源提示。')

// 实际外观页：仅调整选项顺序，挂载不得覆盖任何已保存的主题/色板。
const appearanceSource = await readFile(new URL('../src/features/settings/AppearancePage.tsx', import.meta.url), 'utf8')
const appearanceExports = {}
let appearance = { theme: 'light', palette: 'sprout', reduced_motion: false }
const appearanceWrites = []
const appearanceModules = {
  'react/jsx-runtime': modules['react/jsx-runtime'],
  '@/components/ui/segmented': { Segmented: 'segmented' },
  '@/components/ui/switch': { Switch: 'switch' },
  '@/lib/queries': {
    useAppearance: () => ({ data: { settings: appearance }, error: null }),
    useAppearanceSet: () => ({ mutate: (value) => appearanceWrites.push(value), isPending: false }),
  },
}
vm.runInNewContext(ts.transpileModule(appearanceSource, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
}).outputText, { exports: appearanceExports, require: (name) => appearanceModules[name] })
for (const theme of ['light', 'dark', 'auto']) {
  appearance = { ...appearance, theme, palette: 'neutral' }
  const page = appearanceExports.AppearancePage()
  const themeControl = nodes(page).find((node) => node.props?.['aria-label'] === '主题')
  assert.deepEqual(Array.from(themeControl.props.options, (item) => item.value), ['light', 'dark', 'auto'])
  assert.equal(themeControl.props.value, theme)
  assert.equal(nodes(page).find((node) => node.props?.['aria-label'] === '强调色').props.value, 'neutral')
}
assert.equal(appearanceWrites.length, 0)
const uiSource = await readFile(new URL('../src/stores/ui.ts', import.meta.url), 'utf8')
assert.match(uiSource, /theme: 'light'/)
assert.match(uiSource, /palette: 'sprout'/)
console.log('外观默认light+sprout、浅/深/auto顺序、三种已保存主题及neutral偏好挂载零写通过。')
