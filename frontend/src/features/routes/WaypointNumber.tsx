import { useId } from 'react'
import { Input } from '@/components/ui/input'
import { baseline900ToLocalSmooth, smoothSpeedScale } from '@/lib/altitude-speed'
import { numericKey, numericLabel, numericRange, parsePointNumeric, stepAltitude, type NumericField } from '@/lib/numeric-edit'
import { upgradeRouteActions } from '@/lib/route-departure'
import { useRouteDraft } from '@/stores/routeDraft'
import { cn } from '@/lib/utils'

/** 文本中间态不写回坐标；完整值在失焦/Enter提交，Esc恢复上次有效值。 */
export function WaypointNumber({
  pointId,
  field,
  value,
  className,
  label,
  panelSpeed,
}: {
  pointId: string
  field: NumericField
  value: number
  className?: string
  label?: string
  panelSpeed?: number
}) {
  const key = numericKey(pointId, field)
  const edit = useRouteDraft((state) => state.numericEdits[key])
  const route = useRouteDraft(s => s.route)
  const point = route && upgradeRouteActions(route).waypoints.find(p => p.id === pointId)
  const displayValue = panelSpeed !== undefined ? baseline900ToLocalSmooth(value, panelSpeed) : value
  const text = edit?.text ?? String(displayValue),
    parsed = parsePointNumeric(text, field, point ?? undefined, panelSpeed),
    errorId = useId()
  const commit = () => useRouteDraft.getState().commitNumeric(key)
  const [rawLow, rawHigh] = numericRange(field)
  const low = rawLow
  const high = panelSpeed !== undefined ? Math.round(rawHigh * smoothSpeedScale(panelSpeed) * 100) / 100 : rawHigh
  return (
    <>
      <Input
        aria-label={label ?? (field === 'x' || field === 'y' ? `航点 ${field.toUpperCase()}` : numericLabel(field))}
        type="text"
        role="spinbutton"
        inputMode="decimal"
        data-waypoint-input={key}
        aria-valuemin={low}
        aria-valuemax={high}
        aria-valuenow={parsed.ok ? parsed.value : undefined}
        aria-valuetext={text}
        aria-invalid={!parsed.ok}
        aria-describedby={!parsed.ok ? errorId : undefined}
        title={
          !parsed.ok
            ? parsed.message
            : field === 'altitude_seconds'
              ? '−15～15 秒；正数上升、负数下降。上下键每次 0.1 秒，Shift 加上下键每次 1 秒；Enter 提交，Esc 取消输入'
              : field === 'landing_seconds'
                ? `退出飞行后等待落地的秒数（${low}～${high}）；Enter提交，Esc取消输入`
                : field.startsWith('action:') ? '动作持续或等待秒数；Enter提交，Esc取消输入' : field.startsWith('sprint:') ? `${numericLabel(field)}（0～1800 秒，持续时长必须大于 0）；Enter 提交，Esc 取消输入` : '世界坐标；Enter提交，Esc取消输入'
        }
        className={cn(
          'mt-1 h-7 min-w-0 px-2 font-mono text-xs tabular-nums aria-invalid:border-destructive',
          className,
        )}
        value={text}
        onChange={(event) => useRouteDraft.getState().stageNumeric(pointId, field, event.target.value, panelSpeed)}
        onFocus={() => useRouteDraft.getState().beginEdit(key)}
        onBlur={() => {
          commit()
          useRouteDraft.getState().endEdit(key)
        }}
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing) return
          if (event.key === 'Enter') {
            event.preventDefault()
            if (commit()) {
              useRouteDraft.getState().endEdit(key)
              useRouteDraft.getState().beginEdit(key)
            }
          } else if (event.key === 'Escape') {
            event.preventDefault()
            event.stopPropagation()
            useRouteDraft.getState().cancelNumeric(key)
            useRouteDraft.getState().endEdit(key)
            useRouteDraft.getState().beginEdit(key)
          } else if (
            !event.ctrlKey &&
            !event.metaKey &&
            !event.altKey &&
            (event.key === 'ArrowUp' || event.key === 'ArrowDown')
          ) {
            event.preventDefault()
            if (field === 'altitude_seconds' && !parsed.ok) return
            const start = parsed.ok ? parsed.value : displayValue
            const direction = event.key === 'ArrowUp' ? 1 : -1
            const next = field === 'altitude_seconds' ? stepAltitude(start, direction, event.shiftKey) :
              Math.round((start + direction * (event.shiftKey ? 1 : 0.1)) * 1e10) / 1e10
            if (next >= low && next <= high) {
              useRouteDraft.getState().stageNumeric(pointId, field, String(next), panelSpeed)
              commit()
            }
          }
        }}
      />
      {!parsed.ok && (
        <span id={errorId} className="sr-only">
          {parsed.message}
        </span>
      )}
    </>
  )
}
