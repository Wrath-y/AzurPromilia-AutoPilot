/**
 * 900 速基准与当前坐骑面板速度换算，以及「边飞边调 ↔ 悬停调整」等效高度时长换算。
 * 参数与后端 src/autopilot/terrain_altitude.py、src/autopilot/aa_runner.py 严格对齐。
 */

export const BASELINE_PANEL_SPEED = 900
export const VERTICAL_SECONDS_MAX = 15

// 380 帧实测标定垂速（m/s）与起停惯性死区（s）
const STOP_ASCEND_MPS = 8.74
const STOP_ASCEND_DEADBAND_S = 0.34
const STOP_DESCEND_MPS = 8.72
const STOP_DESCEND_DEADBAND_S = 0.36
const SMOOTH_ASCEND_MPS = 6.21
const SMOOTH_ASCEND_DEADBAND_S = 0.28
const SMOOTH_DESCEND_MPS = 6.06
const SMOOTH_DESCEND_DEADBAND_S = 0.19

const roundTo = (value: number, digits: number) => {
  const factor = 10 ** digits
  return Math.round(value * factor) / factor
}

export function normalizePanelSpeed(raw: unknown): number {
  const n = Number(raw)
  return Number.isFinite(n) && n > 0 ? n : BASELINE_PANEL_SPEED
}

/** 边飞边调时长缩放系数（与后端 _scale_smooth_altitude_seconds 一致）。 */
export function smoothSpeedScale(panelSpeed: number): number {
  const eff = Math.max(300, normalizePanelSpeed(panelSpeed))
  return Math.max(0.55, Math.min(1.85, BASELINE_PANEL_SPEED / eff))
}

/** 存盘的 900 速基准秒数 -> 当前坐骑面板速下的实际显示秒数（保留 2 位小数）。 */
export function baseline900ToLocalSmooth(raw900: number, panelSpeed: number): number {
  if (!Number.isFinite(raw900) || raw900 <= 0) return 0
  return roundTo(raw900 * smoothSpeedScale(panelSpeed), 2)
}

/** 用户按当前坐骑面板速输入的秒数 -> 存盘用的 900 速基准秒数（保留 3 位小数，防反复分享漂移）。 */
export function localSmoothToBaseline900(localSeconds: number, panelSpeed: number): number {
  if (!Number.isFinite(localSeconds) || localSeconds <= 0) return 0
  const raw = localSeconds / smoothSpeedScale(panelSpeed)
  return Math.max(0.01, Math.min(VERTICAL_SECONDS_MAX, roundTo(raw, 3)))
}

/**
 * 在「边飞边调（900 速基准）」与「悬停调整（原地升降）」之间切换时，
 * 按相同垂直高度变化 ΔY 折算目标模式下的等效时长（保留 3 位小数）。
 */
export function convertVerticalModeSeconds(
  seconds: number,
  kind: 'ascend' | 'descend',
  fromMode: 'smooth' | 'stop',
  toMode: 'smooth' | 'stop',
): number {
  if (!Number.isFinite(seconds) || seconds <= 0 || fromMode === toMode) return seconds
  const params = (mode: 'smooth' | 'stop'): [number, number] => {
    if (kind === 'ascend') {
      return mode === 'smooth'
        ? [SMOOTH_ASCEND_MPS, SMOOTH_ASCEND_DEADBAND_S]
        : [STOP_ASCEND_MPS, STOP_ASCEND_DEADBAND_S]
    }
    return mode === 'smooth'
      ? [SMOOTH_DESCEND_MPS, SMOOTH_DESCEND_DEADBAND_S]
      : [STOP_DESCEND_MPS, STOP_DESCEND_DEADBAND_S]
  }
  const [fromRate, fromDead] = params(fromMode)
  const [toRate, toDead] = params(toMode)
  const deltaM = Math.max(0, seconds - fromDead) * fromRate
  if (deltaM <= 1e-4) return Math.max(0.1, Math.min(VERTICAL_SECONDS_MAX, roundTo(seconds, 3)))
  const converted = deltaM / toRate + toDead
  return Math.max(0.1, Math.min(VERTICAL_SECONDS_MAX, roundTo(converted, 3)))
}

export function formatSecondsCompact(value: number, maxDecimals = 2): string {
  if (!Number.isFinite(value)) return '0'
  return Number(value.toFixed(maxDecimals)).toString()
}
