import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { setTimeout as wait } from 'node:timers/promises'
import { QueryClient, QueryObserver } from '@tanstack/react-query'
import ts from 'typescript'

async function load(name) {
  const source = await readFile(new URL(`../src/lib/${name}.ts`, import.meta.url), 'utf8')
  const { outputText } = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } })
  return import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`)
}
const { recordingAllowed, recordingPaths, gapJoins, previewPaths, previewOptions, defaultSmoothing, previewDelayMs, signedSeconds } = await load('recording')
assert.equal(recordingAllowed(), false)
for (const readonly of [true, false]) for (const simulate of [true, false]) {
  assert.equal(recordingAllowed({ ok: true, readonly, simulate }), !readonly && !simulate)
}
assert.equal(recordingAllowed({ ok: true, readonly: false }), false)
const point = (segment, x) => ({ x, y: 0, segment, t: x / 10, heading: null })
const raw = Array.from({ length: 5000 }, (_, i) => point(i < 3000 ? 1 : 2, i))
const lines = recordingPaths([...raw, point(2, NaN), point(2, 5010)])
assert.deepEqual(lines.map(line => line.length), [3000, 2000, 1])
assert.deepEqual(gapJoins(lines).map(join => join.map(p => p.x)), [[2999, 3000], [4999, 5010]])
const result = { ok: true, route: { id: 'fixture', waypoints: [raw[0], raw[2999], raw[3000], raw.at(-1)] },
  issues: ['复核'], stats: { samples: 5000, waypoints: 4, gaps: 1 }, gap_edges: [2],
  altitude_groups: [{ waypoint_id: 'w0', net_seconds: 1.25, mode: 'smooth', inputs: [{ id: 'a', seconds: 2, start: 0, end: 2 }, { id: 'b', seconds: -0.75, start: 2, end: 2.75 }] }] }
assert.deepEqual(previewPaths(result), [result.route.waypoints.slice(0, 2), result.route.waypoints.slice(2)])
assert.deepEqual(gapJoins(previewPaths(result)), [[raw[2999], raw[3000]]])
assert.deepEqual(result.altitude_groups[0].inputs.map(a => signedSeconds(a.seconds)), ['+2.00 秒', '-0.75 秒'])

// 使用界面实际采用的查询配置与两个订阅者：网络替身故意忽略取消，旧响应最后才返回。
const session = { session_id: 's1', status: 'stopped', map_id: 'island', seq: 9, points: raw }
const pending = []
const request = (id, strength, signal) => new Promise(resolve => pending.push({ id, strength, signal, resolve }))
const opts = (strength, snapshot = session) => previewOptions(snapshot, 'island', strength, strength !== defaultSmoothing, request)
for (const invalid of [{ status: 'recording' }, { status: 'idle' }, { map_id: 'other' }, { points: raw.slice(0, 1) }]) assert.equal(opts(50, { ...session, ...invalid }).enabled, false)
const client = new QueryClient()
const panel = new QueryObserver(client, opts(defaultSmoothing)), map = new QueryObserver(client, opts(defaultSmoothing))
const unsub = [panel.subscribe(() => {}), map.subscribe(() => {})]
const observers = [panel, map]
const update = (strength, snapshot) => observers.forEach(o => o.setOptions(opts(strength, snapshot)))
assert.equal(defaultSmoothing, 50)
assert.deepEqual(pending.map(r => r.strength), [50]) // 默认预览立即请求且不重复。
pending[0].resolve(result)
await wait(0)
assert.equal(panel.getCurrentResult().data, map.getCurrentResult().data)
assert.deepEqual(map.getCurrentResult().data, result)
update(0)
assert.ok(observers.every(o => o.getCurrentResult().data === undefined))
update(30); update(60); update(100)
await wait(previewDelayMs + 25)
assert.deepEqual(pending.map(r => r.strength), [50, 100])
update(0)
await wait(previewDelayMs + 25)
const newest = { ...result, route: { ...result.route, id: '最新强度' } }
pending[2].resolve(newest); await wait(0)
pending[1].resolve({ ...result, route: { ...result.route, id: '不应出现' } }); await wait(0)
assert.ok(pending[1].signal.aborted)
assert.ok(observers.every(o => o.getCurrentResult().data.route.id === '最新强度'))
update(50, { ...session, seq: 10 })
update(50, { ...session, session_id: 's2', seq: 1 })
assert.deepEqual(pending.slice(-2).map(r => r.id), ['s1', 's2'])
pending.at(-1).resolve(result); await wait(0)
pending.at(-2).resolve(newest); await wait(0)
assert.ok(observers.every(o => o.getCurrentResult().data.route.id === 'fixture'))
update(50, { ...session, status: 'idle', session_id: null }); assert.ok(observers.every(o => !o.getCurrentResult().data))
unsub.forEach(fn => fn()); client.clear()

// 测试进程内的五项 API；不访问服务器或用户目录。
globalThis.window = { location: { href: 'http://localhost/' } }
globalThis.sessionStorage = { getItem: () => 'fixture' }
const calls = []
globalThis.fetch = async (url, init) => {
  calls.push([url, init.method ?? 'GET', init.body && JSON.parse(init.body)])
  return Response.json(url.endsWith('/draft') ? result : { ok: true, recording: { seq: calls.length } })
}
const { api } = await load('api')
assert.equal((await api.recording(new AbortController().signal)).seq, 1)
assert.equal((await api.recordingStart('island', '长按空格')).seq, 2)
assert.equal((await api.recordingEnd('stop', 's1')).seq, 3)
assert.deepEqual(await api.recordingDraft('s1', 50), result)
assert.equal((await api.recordingEnd('cancel', 's1')).seq, 5)
assert.deepEqual(calls, [
  ['/api/recording', 'GET', undefined], ['/api/recording/start', 'POST', { map_id: 'island', takeoff_mode: '长按空格' }],
  ['/api/recording/stop', 'POST', { session_id: 's1' }], ['/api/recording/draft', 'POST', { session_id: 's1', smoothing: 50 }],
  ['/api/recording/cancel', 'POST', { session_id: 's1' }],
])
// 常驻坐标与录制互相独立：校验源时间封装、上下文水位与本地450ms期限。
const { ManualPoseGate, MANUAL_POLL_MS } = await load('manual-observation')
assert.ok(MANUAL_POLL_MS < 450)
const gate = new ManualPoseGate()
let clock = 10000, mono = 1000
const manual = (seq, captured, extra = {}) => ({ ok: true, readonly: true, enabled: true,
  observation: { status: 'observing', map_id: 'island', observation_id: 'manual-a', stage: '只读坐标观察',
    current: { source: 'manual_sift', map_id: 'island', observation_id: 'manual-a', frame_seq: seq,
      captured_at: captured, expires: captured + .45, expires_at_ms: clock + 400, x: seq, y: 2,
      heading: 30, ...extra } } })
gate.reset('scope-a', clock - 100)
const accept = (state, scope = 'scope-a') => gate.receive(state, 'island', scope, clock, mono)
assert.equal(accept(manual(1, 1)).x, 1)
const first = gate.current, expires = first.expires_at_ms
assert.equal(accept(manual(1, 1, { x: 999, heading: 70, expires_at_ms: clock + 440 })), first)
assert.equal(gate.current.expires_at_ms, expires)
assert.equal(accept(manual(2, 1.12, { heading: null })).heading, null)
clock += 400; mono += 400
assert.equal(gate.read('scope-a', clock, mono), null)
assert.equal(accept(manual(2, 1.12)), null)
assert.equal(accept(manual(3, 1.24)).x, 3)
assert.equal(accept({ ...manual(4, 1.36), enabled: false }), null)
assert.equal(accept(manual(3, 1.24)), null)
gate.reset('scope-b', clock)
assert.equal(gate.read('scope-a', clock, mono), null)
assert.equal(accept(manual(4, 1.36), 'scope-b'), null) // 捕获早于切图/重连/开关边界。
clock += 100; mono += 100
assert.equal(accept(manual(5, 1.48), 'scope-b').x, 5)
for (const change of [{ map_id: 'other' }, { observation_id: 'old' }, { frame_seq: 0 }, { captured_at: NaN },
  { expires: 99 }, { source: 'search_hint' }, { heading: Infinity }, { expires_at_ms: clock + 451 }]) {
  assert.equal(accept(manual(6, 1.6, change), 'scope-b'), null)
}
const nextSession = manual(1, 2., { observation_id: 'manual-b' })
nextSession.observation.observation_id = 'manual-b'
assert.equal(accept(nextSession, 'scope-b').frame_seq, 1)
assert.equal(gate.read('scope-b', clock - 100, mono + 450), null) // 本地时钟回拨不能延长源帧。
assert.equal(accept(manual(99, 3.), 'scope-b'), null) // 退役身份即使带较新时间也不能复活。
const nativeFetch = globalThis.fetch
let manualOptions
globalThis.fetch = async (url, init) => { assert.equal(url, '/api/manual-observation'); manualOptions = init; return Response.json(manual(7, 1.72)) }
await api.manualObservation(new AbortController().signal)
assert.equal(manualOptions.cache, 'no-store')
assert.equal(manualOptions.headers['X-Kibo-Token'], 'fixture')
globalThis.fetch = nativeFetch
console.log('录制及常驻坐标：5000点轨迹、双订阅预览、API鉴权、源帧水位、身份隔离和450ms撤点通过。')
