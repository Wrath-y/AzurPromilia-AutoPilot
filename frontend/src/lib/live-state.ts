import type { Snapshot } from './types'

/** 引擎发布分数，契约替身也可能发布百分比；无法解析时保持未知。 */
export function progressPercent(value: unknown): number | null {
  const text = String(value ?? '').trim()
  const percent = /^(\d+(?:\.\d+)?)\s*%$/.exec(text)
  const fraction = /^(\d+)\s*\/\s*(\d+)$/.exec(text)
  const result = percent
    ? Number(percent[1])
    : fraction && Number(fraction[2]) > 0
      ? (Number(fraction[1]) / Number(fraction[2])) * 100
      : NaN
  return Number.isFinite(result) ? Math.min(100, Math.max(0, result)) : null
}

export function discoveryCount(info: Snapshot['info']): number | null {
  // 与旧 Qt 的真实引擎字段兼容；路径仍由“其他”遥测保留供诊断。
  const legacy = /^\d+$/.exec(
    String(info['Special icon sightings'] ?? '')
      .split('|')[0]
      .trim(),
  )
  const raw = legacy ? legacy[0] : info['发现计数']
  if (raw === null || raw === undefined || String(raw).trim() === '' || typeof raw === 'boolean') return null
  const count = Number(raw)
  return Number.isSafeInteger(count) && count >= 0 ? count : null
}

/** 指定历史记录不轮询；运行、暂停期间只刷新最新 viewer。 */
export const viewerRefreshInterval = (run: string | null, active: boolean): number | false =>
  !run && active ? 1_000 : false
export const isLiveViewer = (key: readonly unknown[]) => key[0] === 'viewer' && key[2] === null
