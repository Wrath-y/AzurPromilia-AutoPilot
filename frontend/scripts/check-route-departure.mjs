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
const { altitudeAction, departureAltitudeWarnings } = await load('../src/lib/route-departure.ts')
const p = (id, altitude_seconds = 0, ground_arrival = false) => ({ id, altitude_seconds, ground_arrival })
const ids = (points) => departureAltitudeWarnings(points).map((w) => w.pointId)

// 普通航线：TP 出发点没填升降 → 提醒；填了正数 → 不提醒。
assert.deepEqual(ids([p('a'), p('b'), p('c')]), ['a'])
assert.deepEqual(ids([p('a', 7), p('b'), p('c')]), [])
// 负数（下降）也提醒：起飞后不能先往下。
assert.deepEqual(ids([p('a', -1), p('b')]), ['a'])
// 203 型：先陆行到 b，再飞 → 提醒陆行结束点 b，而不是 TP 出发点 a。
assert.deepEqual(ids([p('a'), p('b', 0, true), p('c'), p('d')]), ['b'])
assert.deepEqual(ids([p('a'), p('b', 7, true), p('c'), p('d')]), [])
// 连续陆行：只看最后一个陆行点；中途再次陆行后起飞也要提醒。
assert.deepEqual(ids([p('a'), p('b', 0, true), p('c', 0, true), p('d'), p('e', 0, true), p('f')]), ['c', 'e'])
// 中途普通飞行点不提醒；全程陆行没有起飞点。
assert.deepEqual(ids([p('a', 7), p('b'), p('c', 0), p('d')]), [])
assert.deepEqual(ids([p('a'), p('b', 0, true)]), [])
assert.match(departureAltitudeWarnings([p('a'), p('b')])[0].message, /航点 1 是 TP 出发点/)
assert.match(departureAltitudeWarnings([p('a'), p('b', 0, true), p('c')])[0].message, /航点 2 是陆行结束点/)
const recorded = { id: 'rec-99a6c519b849-all' }
const prefix = [p('tp'), p('w1', 1), p('w25')]
assert.deepEqual(departureAltitudeWarnings(prefix, recorded), [])
assert.equal(departureAltitudeWarnings(prefix, { id: 'custom' }).length, 1)
assert.equal(departureAltitudeWarnings([p('tp'), { ...p('w1', 1), must_reach: true }, p('w25')], recorded).length, 1)
console.log('route departure: ok')

for (const sign of [1, -1]) {
  for (const duration of [0.01, 0.1, 3, 3.01, 3.1, 15]) {
    const point = Object.freeze({ altitude_seconds: sign * duration })
    const action = altitudeAction(point)
    assert.equal(action.direction, sign > 0 ? '上升' : '下降')
    assert.equal(action.duration, duration)
    assert.equal(action.mode, duration <= 3 ? 'smooth' : 'stop')
    assert.equal(action.description, `${action.direction} ${Number.isInteger(duration) ? `${duration}.0` : duration} 秒 · 按时长：${duration <= 3 ? '不停' : '停车'}`)
    for (const mode of ['stop', 'smooth']) assert.equal(altitudeAction({ ...point, altitude_mode: mode }).mode, mode)
  }
}
assert.equal(altitudeAction({}), null)
assert.equal(altitudeAction({ altitude_seconds: 0, altitude_mode: 'smooth' }), null)
