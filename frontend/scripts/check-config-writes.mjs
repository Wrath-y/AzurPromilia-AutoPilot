import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'

async function load(path) {
  const source = await readFile(new URL(path, import.meta.url), 'utf8')
  const output = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText
  return import(`data:text/javascript;base64,${Buffer.from(output).toString('base64')}`)
}
const { ConfigWriteQueue } = await load('../src/lib/config-writes.ts')
const initial = () => ({
  ready: true,
  readonly: true,
  categories: [
    {
      key: 'routes',
      items: [
        { key: '巡航航线', value: [], default: ['201'] },
        { key: '运行模式', value: '完整巡航', default: '完整巡航' },
      ],
    },
  ],
})
const value = (schema, key = '巡航航线') => schema.categories[0].items.find((item) => item.key === key).value
const select = (id) => ({ kind: 'set', key: '巡航航线', value: (current) => [...current, id] })
function fixture() {
  let schema = initial()
  const original = structuredClone(schema)
  const calls = []
  let idle = 0
  const queue = new ConfigWriteQueue(
    () => schema,
    (next) => {
      schema = next
    },
    (change) => new Promise((resolve, reject) => calls.push({ change, resolve, reject })),
    () => {
      idle++
    },
  )
  return { queue, calls, original, schema: () => schema, idle: () => idle }
}

// 快速点击来自同一份旧渲染，也必须合并；服务端始终只收到一个在途写入。
{
  const f = fixture()
  const first = f.queue.enqueue(select('201'))
  const second = f.queue.enqueue(select('202'))
  assert.equal(f.calls.length, 1)
  assert.deepEqual(value(f.schema()), ['201', '202'])
  assert.deepEqual(value(f.queue.receive(initial())), ['201', '202'])
  assert.deepEqual(value(f.original), [])
  f.calls[0].resolve({ ok: true })
  await first
  assert.equal(f.calls.length, 2)
  assert.deepEqual(f.calls[1].change.value, ['201', '202'])
  f.calls[1].resolve({ ok: true })
  await second
  assert.deepEqual(value(f.schema()), ['201', '202'])
  assert.equal(f.idle(), 1)
}
// 前一个写入失败时回滚，再把后续独立操作应用到已确认的值。
{
  const f = fixture()
  const first = f.queue.enqueue(select('201')).catch((error) => error)
  const second = f.queue.enqueue(select('202'))
  f.calls[0].resolve({ ok: false, error: '临时写入失败' })
  assert.match((await first).message, /临时写入失败/)
  assert.deepEqual(f.calls[1].change.value, ['202'])
  assert.deepEqual(value(f.schema()), ['202'])
  f.calls[1].resolve({ ok: true })
  await second
  const failure = f.queue.enqueue(select('203')).catch((error) => error)
  f.calls[2].reject(new Error('连接中断'))
  assert.match((await failure).message, /连接中断/)
  assert.deepEqual(value(f.schema()), ['202'])
}
// 全部恢复与单项写入使用同一队列；失败恢复不覆盖其他已确认项。
{
  const f = fixture()
  const mode = f.queue.enqueue({ kind: 'set', key: '运行模式', value: '仅录制' })
  const reset = f.queue.enqueue({ kind: 'reset' }).catch((error) => error)
  const route = f.queue.enqueue(select('202'))
  f.calls[0].resolve({ ok: true })
  await mode
  f.calls[1].reject(new Error('重置失败'))
  assert.match((await reset).message, /重置失败/)
  assert.equal(value(f.schema(), '运行模式'), '仅录制')
  assert.deepEqual(f.calls[2].change.value, ['202'])
  f.calls[2].resolve({ ok: true })
  await route
  const one = f.queue.enqueue({ kind: 'reset', key: '巡航航线' })
  assert.deepEqual(value(f.schema()), ['201'])
  f.calls[3].resolve({ ok: true })
  await one
  assert.equal(value(f.schema(), '运行模式'), '仅录制')
  await assert.rejects(f.queue.enqueue({ kind: 'set', key: '未知项', value: 0 }), /尚未就绪/)
}
{
  const queue = new ConfigWriteQueue(
    () => ({ ready: false }),
    () => {},
    () => {},
    () => {},
  )
  await assert.rejects(queue.enqueue(select('201')), /尚未就绪/)
}

// 地图切换返回的依赖配置成为确认基线，不能继续使用旧地图的选项/值。
{
  const f = fixture()
  const write = f.queue.enqueue({ kind: 'set', key: '运行模式', value: '录制模式' })
  const schema = initial()
  schema.map_id = 'other'
  schema.categories[0].items[0].options = ['401']
  schema.categories[0].items[0].value = ['401']
  f.calls[0].resolve({ ok: true, schema })
  await write
  assert.equal(f.schema().map_id, 'other')
  assert.deepEqual(value(f.schema()), ['401'])
}

// 真实 API 请求函数：HTTP 200 的业务失败、无效 JSON、HTTP 错误及令牌头。
globalThis.window = { location: { href: 'http://localhost/?t=test-token' }, history: { replaceState: () => {} } }
globalThis.sessionStorage = { setItem: () => {}, getItem: () => null }
const { api, ApiError } = await load('../src/lib/api.ts')
let requested
let response = new Response(JSON.stringify({ ok: false, error: '磁盘写入失败' }))
globalThis.fetch = async (path, init) => {
  requested = { path, init }
  return response
}
await assert.rejects(
  api.configSet('巡航航线', []),
  (error) => error instanceof ApiError && error.message === '磁盘写入失败',
)
assert.equal(requested.init.headers['X-Kibo-Token'], 'test-token')
assert.equal(requested.init.method, 'POST')
response = new Response(JSON.stringify({ ok: false }))
await assert.rejects(api.configReset(), /操作未成功/)
response = new Response(JSON.stringify({ detail: '未授权' }), { status: 401 })
await assert.rejects(api.configSet('巡航航线', []), (error) => error.status === 401 && error.message === '未授权')
response = new Response('<html>服务器错误</html>')
await assert.rejects(api.configReset(), /有效的 JSON/)
response = new Response(JSON.stringify({ ok: true, readonly: true }))
assert.deepEqual(await api.configSet('巡航航线', ['201']), { ok: true, readonly: true })
console.log('配置写入：并发合并、串行请求、失败回滚、重置排序、旧读取保护与 API 失败回归通过')
