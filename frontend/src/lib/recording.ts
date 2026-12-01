import type { HealthStatus, ManualRecording, RecordingPoint, RecordingPreview, WorldPoint } from './types'

/** 未取得明确的可写、非模拟健康状态时，不向录制端点发命令。 */
export const recordingAllowed = (health?: Pick<HealthStatus, 'ok' | 'readonly' | 'simulate'>) =>
  health?.ok === true && health.readonly === false && health.simulate === false

export const defaultSmoothing = 50
export const previewDelayMs = 180

/** 地址同时标识停止快照与强度。旧请求即使不响应 abort，也不能发布到新地址。 */
export function previewOptions(state: ManualRecording | undefined, mid: string, smoothing: number, edited: boolean,
  request: (session: string, smoothing: number, signal: AbortSignal) => Promise<RecordingPreview>) {
  const session = state?.status === 'stopped' && state.map_id === mid ? state.session_id : null
  return {
    queryKey: ['recording-preview', mid, session, session ? state?.seq : null, smoothing] as const,
    enabled: !!session && (state?.points.length ?? 0) >= 2,
    retry: false as const, staleTime: Infinity, gcTime: 0,
    queryFn: async ({ signal }: { signal: AbortSignal }) => {
      if (!session) throw new Error('请先停止当前地图的录制。')
      signal.throwIfAborted()
      if (edited) await new Promise<void>((resolve, reject) => {
        const abort = () => { clearTimeout(timer); reject(signal.reason) }
        const timer = setTimeout(() => { signal.removeEventListener('abort', abort); resolve() }, previewDelayMs)
        signal.addEventListener('abort', abort, { once: true })
      })
      return request(session, smoothing, signal)
    },
  }
}

/** 实测线与未采样连接始终分开；不在点与点之间伪造采样。 */
export function recordingPaths(points: readonly RecordingPoint[]) {
  const paths: RecordingPoint[][] = []
  let current: RecordingPoint[] | undefined
  for (const point of points) {
    if (!Number.isFinite(point.x) || !Number.isFinite(point.y) || !Number.isInteger(point.segment) || point.segment < 1) {
      current = undefined
      continue
    }
    if (!current || current[0].segment !== point.segment) {
      current = []
      paths.push(current)
    }
    current.push(point)
  }
  return paths
}

export function gapJoins<T extends WorldPoint>(paths: T[][]): T[][] {
  return paths.slice(1).map((path, i) => [paths[i][paths[i].length - 1], path[0]])
}

export function previewPaths(preview: RecordingPreview) {
  const gaps = new Set(preview.gap_edges)
  const paths: WorldPoint[][] = []
  preview.route.waypoints.forEach((point, i) => {
    if (i === 0 || gaps.has(i)) paths.push([])
    paths[paths.length - 1].push(point)
  })
  return paths
}

export const signedSeconds = (seconds: number) => `${seconds > 0 ? '+' : ''}${seconds.toFixed(2)} 秒`
