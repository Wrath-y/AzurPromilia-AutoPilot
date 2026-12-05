import type { Waypoint } from './types'
import { localSmoothToBaseline900, smoothSpeedScale } from './altitude-speed'

type BaseField = 'x' | 'y' | 'altitude_seconds' | 'landing_seconds'
type IntervalField = 'offset_seconds' | 'duration_seconds'
export type NumericField = BaseField | `sprint:${number}:${IntervalField}` | `action:${string}:seconds`
export const actionField = (field: string) => /^action:(.+):seconds$/.exec(field)?.[1]
export interface NumericEdit {
  pointId: string
  field: NumericField
  text: string
  /** 非空时表示该边飞边调动作按此面板速度输入，提交时折算为 900 速基准存盘。 */
  panelSpeed?: number
}
export const numericKey = (pointId: string, field: NumericField) => JSON.stringify([pointId, field])
export function sprintField(field: string) {
  const match = /^sprint:(\d+):(offset_seconds|duration_seconds)$/.exec(field)
  return match ? { index: Number(match[1]), name: match[2] as IntervalField } : undefined
}
export const numericLabel = (field: NumericField) => {
  const sprint = sprintField(field)
  if (sprint) return `Shift 区间 ${sprint.index + 1} ${sprint.name === 'offset_seconds' ? '起始偏移' : '持续时长'}`
  if (actionField(field)) return '动作秒数'
  return field === 'altitude_seconds' ? '升降秒数' : field === 'landing_seconds' ? '落地等待秒数' : field.toUpperCase()
}
/** 与 src/map/patrol_routes.py 的校验范围一致。 */
export const LANDING_SECONDS_MAX = 10
export function numericRange(field: NumericField): [number, number] {
  if (field === 'altitude_seconds') return [-15, 15]
  if (field === 'landing_seconds') return [0, LANDING_SECONDS_MAX]
  if (sprintField(field)) return [0, 1800]
  if (actionField(field)) return [0, 15]
  return [-1e12, 1e12]
}
export function numericValue(point: Partial<Waypoint>, field: NumericField) {
  const sprint = sprintField(field)
  const action = actionField(field)
  if (action) return point.actions?.find(a => a.id === action)?.seconds ?? 0
  return (sprint ? point.sprint_intervals?.[sprint.index]?.[sprint.name] : point[field as BaseField]) ?? 0
}
export function writeNumeric(point: Waypoint, field: NumericField, value: number) {
  const sprint = sprintField(field)
  const action = actionField(field)
  if (action) { const target = point.actions?.find(a => a.id === action); if (target) target.seconds = value }
  else if (!sprint) point[field as BaseField] = value
  else {
    const interval = point.sprint_intervals?.[sprint.index]
    if (interval) interval[sprint.name] = value
  }
}
export function parsePointNumeric(text: string, field: NumericField, point?: Partial<Waypoint>, panelSpeed?: number) {
  const action = point?.actions?.find(a => a.id === actionField(field))
  const isSmoothVertical = Boolean(
    panelSpeed !== undefined
    && (action?.kind === 'ascend' || action?.kind === 'descend')
    && (action.mode ?? ((action.seconds ?? 0) <= 3 ? 'smooth' : 'stop')) === 'smooth',
  )
  if (isSmoothVertical && panelSpeed !== undefined) {
    const clean = text.trim()
    if (!clean) return { ok: false as const, message: '请输入数值，不能留空。' }
    if (clean.endsWith('.') || !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(clean))
      return { ok: false as const, message: '输入尚未完成，请填写完整数值。' }
    const value = Number(clean)
    if (!Number.isFinite(value) || value <= 0) return { ok: false as const, message: '上升或下降时长必须大于0秒。' }
    const maxLocal = Math.round(15 * smoothSpeedScale(panelSpeed) * 100) / 100
    if (value > maxLocal + 1e-6 || localSmoothToBaseline900(value, panelSpeed) > 15) {
      return { ok: false as const, message: `当前面板速下边飞边调时长须在 0～${maxLocal} 秒内（对应 900 速基准 ≤ 15 秒）。` }
    }
    return { ok: true as const, value }
  }
  const parsed = parseNumeric(text, field)
  if (!parsed.ok) return parsed
  if (action?.kind === 'land' && parsed.value > 10) return { ok: false as const, message: '落地等待须在0～10秒之间。' }
  if ((action?.kind === 'ascend' || action?.kind === 'descend') && parsed.value <= 0) return { ok: false as const, message: '上升或下降时长必须大于0秒。' }
  return parsed
}

/** 仅在用户按方向键时移动到该方向的下一个刻度，不在加载、显示或保存时改写旧值。 */
export function stepAltitude(value: number, direction: 1 | -1, large = false) {
  const ticks = value * 10
  return ((direction > 0 ? Math.floor(ticks) : Math.ceil(ticks)) + direction * (large ? 10 : 1)) / 10
}
export function parseNumeric(
  text: string,
  field: NumericField,
): { ok: true; value: number } | { ok: false; message: string } {
  const clean = text.trim()
  if (!clean) return { ok: false, message: '请输入数值，不能留空。' }
  if (((field === 'altitude_seconds' || field.startsWith('sprint:') || field.startsWith('action:')) && clean.endsWith('.')) ||
      !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(clean))
    return { ok: false, message: '输入尚未完成，请填写完整数值。' }
  const value = Number(clean)
  if (!Number.isFinite(value)) return { ok: false, message: '数值必须是有限数字。' }
  const [low, high] = numericRange(field)
  if (field.endsWith(':duration_seconds') && value <= 0) return { ok: false, message: '持续时长必须大于 0 秒。' }
  if (value < low || value > high)
    return {
      ok: false,
      message:
        field.startsWith('action:') ? '动作时长须在0～15秒内，落地不超过10秒。' : field.startsWith('sprint:') ? 'Shift 区间时间须在 0～1800 秒内。' : field === 'altitude_seconds'
          ? '升降秒数须在−15～15之间。'
          : field === 'landing_seconds'
            ? `落地等待须在0～${LANDING_SECONDS_MAX}秒之间。`
            : '坐标绝对值不能超过10¹²。',
    }
  return { ok: true, value }
}
