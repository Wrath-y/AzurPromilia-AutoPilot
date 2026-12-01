import type { ObservationDelta, ObservationView, TrajectoryPoint } from './types'

export const OBSERVATION_LIMIT = 8192
export const OBSERVATION_POLL_MS = 750

/** 保序合并REST页；断线重连以游标补读，不从WS最新pose拼轨迹。 */
export function mergeObservations(previous: ObservationView | undefined, delta: ObservationDelta, now = Date.now()): ObservationView {
  if (delta.contract !== 'patrol-observation-v1' || delta.projection_version !== 'trajectory-shape-v1')
    throw new Error('观察流版本不匹配')
  if (!Number.isSafeInteger(delta.next_seq) || delta.next_seq < 0 || delta.points.length > 512)
    throw new Error('观察流分页无效')
  const same = previous?.stream_id === delta.stream_id && previous?.run_id === delta.run_id && previous?.map_id === delta.map_id
  if (same && !delta.reset && delta.next_seq < previous.next_seq) return previous
  const rows: TrajectoryPoint[] = same && !delta.reset ? previous.points.filter(p => (p.seq ?? 0) >= delta.first_seq) : []
  let last = rows.at(-1)?.seq ?? 0
  for (const point of delta.points) {
    if (!Number.isSafeInteger(point.seq) || point.seq! < 1 || point.seq! > delta.next_seq ||
        point.map_id !== delta.map_id || point.run_id !== delta.run_id || ![point.x, point.y].every(Number.isFinite))
      throw new Error('观察点身份或序号不匹配')
    if (point.seq! <= last) continue
    rows.push(point); last = point.seq!
  }
  const points = rows.slice(-OBSERVATION_LIMIT)
  const clipped = rows.length > points.length || (same && (previous.truncated || previous.points.length > 0 && previous.points[0].seq! < delta.first_seq))
  if (points.length && (delta.truncated || clipped) && !points[0].break_reasons?.includes('retention')) points[0] = { ...points[0], break_before: true,
    break_reasons: [...new Set([...(points[0].break_reasons ?? []), 'retention'])] }
  // 空轮询保留点数组身份，避免每750ms重算形状并拆装Leaflet图层。
  const stablePoints = same && !delta.reset && points.length === previous.points.length &&
    points.every((point, index) => point === previous.points[index]) ? previous.points : points
  const native = stablePoints.some(point => point.kind === 'input_track_fix')
  const estimated = points.some(point => point.kind === 'estimated')
  const sweep = delta.sweep ? { ...delta.sweep,
    mode: native && estimated ? 'mixed' as const : native ? 'observation' as const : 'estimated' as const,
    note: native && estimated ? '融合估计与输入轨观测分别扫掠；输入轨不计实际覆盖或今日访问'
      : native ? '输入轨观测扫掠示意；不计实际覆盖或今日访问' : delta.sweep.note } : null
  return { ...delta, sweep, points: stablePoints, truncated: delta.truncated || clipped, received_at_ms: now }
}

/** 补读一次轮询开始时已提交的有界窗口，完成后原子交给查询缓存，reset不发布半条路线。 */
export async function readObservationWindow(
  previous: ObservationView | undefined,
  read: (stream: string | null, after: number) => Promise<ObservationDelta>,
  signal: AbortSignal,
): Promise<ObservationView> {
  let view = previous
  let target: number | undefined
  for (let page = 0; page < 64; page++) {
    signal.throwIfAborted()
    const delta = await read(view?.stream_id ?? null, view?.next_seq ?? 0)
    signal.throwIfAborted()
    const same = view?.stream_id === delta.stream_id && view?.run_id === delta.run_id && view?.map_id === delta.map_id
    if (!same || delta.reset || target === undefined) target = delta.last_seq
    if (view && same && !delta.reset && delta.more && delta.next_seq <= view.next_seq)
      throw new Error('观察流分页未前进')
    view = mergeObservations(view, delta)
    // 运行中新增尾部留给下一轮，避免高采样率让本轮永远追不上。
    if (!delta.more || delta.next_seq >= target) return view
  }
  throw new Error('观察流分页超过有界窗口')
}
