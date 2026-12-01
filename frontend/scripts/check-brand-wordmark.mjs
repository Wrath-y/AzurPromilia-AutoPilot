import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import vm from 'node:vm'
import * as jsxRuntime from 'react/jsx-runtime'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'

const sources = {}
for (const file of ['components/shell/BrandWordmark.tsx', 'components/shell/Rail.tsx', 'features/settings/AboutPage.tsx', 'lib/product.ts']) {
  sources[file] = await readFile(new URL(`../src/${file}`, import.meta.url), 'utf8')
}
function compile(file) {
  const result = ts.transpileModule(sources[file], {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
    reportDiagnostics: true, fileName: file,
  })
  assert.deepEqual(result.diagnostics?.filter((d) => d.category === ts.DiagnosticCategory.Error), [])
  return result.outputText
}
const product = {}
vm.runInNewContext(compile('lib/product.ts'), { exports: product })
const brand = {}
vm.runInNewContext(compile('components/shell/BrandWordmark.tsx'), {
  exports: brand,
  require(name) {
    if (name === 'react/jsx-runtime') return jsxRuntime
    if (name === '@/lib/product') return product
    if (name === '@/lib/utils') return { cn: (...classes) => classes.filter(Boolean).join(' ') }
    throw new Error(`未替换的依赖：${name}`)
  },
})
const markup = renderToStaticMarkup(jsxRuntime.jsx(brand.BrandWordmark, {}))
assert.match(markup, /role="img" aria-label="Autopilot \/ AzurPromilia"/)
assert.match(markup, /font-sans font-semibold tracking-tight/)
assert.match(markup, /tracking-tight leading-tight text-base/)
assert.match(markup, />Autopilot<.*>AzurPromilia</)
assert.match(markup, /var\(--brand-secondary\)/)
assert.doesNotMatch(markup, /<(?:svg|path|image|filter)\b|skew|gradient|shadow/i)
const large = renderToStaticMarkup(jsxRuntime.jsx(brand.BrandWordmark, { large: true }))
assert.match(large, /leading-tight text-xl/)
const rail = sources['components/shell/Rail.tsx']
compile('components/shell/Rail.tsx')
assert.match(rail, /<BrandWordmark className="max-w-\[120px\]"/)
assert.deepEqual([...rail.matchAll(/page: '([^']+)', label:/g)].map((m) => m[1]), ['patrol', 'routes', 'discoveries', 'history', 'appearance', 'settings'])
assert.match(rail, /group-hover:opacity-0 group-focus-visible:opacity-0/)
assert.match(rail, /<BrandMark size=\{46\}/)
assert.match(rail, /<BrandMark size=\{44\}/)
const mark = await readFile(new URL('../src/components/shell/BrandMark.tsx', import.meta.url), 'utf8')
assert.match(mark, /src="\/apap-icon\.png"/)
assert.doesNotMatch(mark, /FallbackMark|<svg|雷达环/)
const css = await readFile(new URL('../src/index.css', import.meta.url), 'utf8')
assert.match(css, /--brand-secondary:/)
const about = sources['features/settings/AboutPage.tsx']
compile('features/settings/AboutPage.tsx')
assert.match(about, /<BrandWordmark large/)
assert.doesNotMatch(about, /PySide6|\bQt\b/)
assert.match(about, /不随代码许可自动授权/)
assert.match(about, /count === 7/)
console.log('原版字体、相近品牌色、两行字标、导航与关于文案检查通过。')
