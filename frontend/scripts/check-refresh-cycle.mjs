import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/lib/refresh-cycle.ts', import.meta.url), 'utf8')
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const { cycleStart, watchRefreshCycle } = await import(
  `data:text/javascript;base64,${Buffer.from(output).toString('base64')}`
)
const boundary = Date.parse('2026-10-25T04:00:00+08:00')
assert.equal(cycleStart(boundary / 1000 - 1), boundary / 1000 - 86400)
assert.equal(cycleStart(boundary / 1000), boundary / 1000)
assert.equal(cycleStart(Date.parse('2026-10-24T20:00:00Z') / 1000), boundary / 1000)
let now = boundary - 2000,
  nextId = 0
const jobs = new Map(),
  changes = []
const watcher = watchRefreshCycle((cycle) => changes.push(cycle), {
  now: () => now,
  schedule: (callback, delay) => {
    const id = ++nextId
    jobs.set(id, { callback, delay })
    return id
  },
  cancel: (id) => jobs.delete(id),
})
assert.equal(changes.length, 0)
assert.equal(jobs.size, 1)
assert.equal([...jobs.values()][0].delay, 2005)
now = boundary + 1000
watcher.check()
assert.deepEqual(changes, [boundary / 1000])
assert.equal(jobs.size, 1)
assert.equal([...jobs.values()][0].delay, 60000)
for (let i = 0; i < 10; i++) watcher.check()
assert.equal(changes.length, 1)
assert.equal(jobs.size, 1)
now += 3 * 86400000
watcher.check()
assert.equal(changes.length, 2)
assert.equal(changes.at(-1), boundary / 1000 + 3 * 86400)
now -= 86400000
watcher.check()
assert.equal(changes.length, 3)
const late = [...jobs.values()][0].callback
watcher.dispose()
watcher.dispose()
assert.equal(jobs.size, 0)
now += 86400000
late()
watcher.check()
assert.equal(changes.length, 3)
assert.equal(jobs.size, 0)
console.log('发现周期：04:00边界、同周期不重绘、休眠/回拨恢复、单计时器与卸载清理回归通过')
