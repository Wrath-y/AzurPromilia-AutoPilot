import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Select } from '@/components/ui/select'
import type { Waypoint } from '@/lib/types'
import { parseNumeric } from '@/lib/numeric-edit'
import { sprintKeys, sprintLimit, useRouteDraft } from '@/stores/routeDraft'
import { WaypointNumber } from './WaypointNumber'

/** 仅渲染选中的区间；未完成的秒数输入由公共草稿管理，不能带错保存或无提示退出。 */
export function SprintEditor({ point }: { point: Waypoint }) {
  const [open, setOpen] = useState(false)
  const [selected, select] = useState(0)
  const intervals = point.sprint_intervals
  const count = intervals?.length ?? 0, index = Math.max(0, Math.min(selected, count - 1))
  const total = useRouteDraft(s => s.route?.waypoints.reduce((n, p) => n + (p.sprint_intervals?.length ?? 0), 0) ?? 0)
  const invalid = useRouteDraft(s => Object.values(s.numericEdits).some(edit => !parseNumeric(edit.text, edit.field).ok))
  const current = intervals?.[index]
  return <details className="pt-1 text-xs" open={open} onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer py-1 font-medium">高级 · Shift 冲刺记录（{count}）</summary>
    {open && <div className="space-y-2 border-l-2 pl-3">
      <p className="text-muted-foreground">相对本航点记录 Shift 的起始偏移、持续秒数和同时按住的键。仅作复核，巡航不会执行这些区间。</p>
      {count > 1 && <Select aria-label="选择 Shift 区间" value={String(index)} onValueChange={v => select(Number(v))} options={intervals!.map((s, i) => ({ value: String(i), label: `区间 ${i + 1} · +${s.offset_seconds} 秒` }))}/>}
      {current && <>
        <div className="grid grid-cols-2 gap-2" key={index}>{(['offset_seconds', 'duration_seconds'] as const).map(field => <label key={field}>
          {field === 'offset_seconds' ? '起始偏移（秒）' : '持续时长（秒）'}<WaypointNumber pointId={point.id} field={`sprint:${index}:${field}`} value={current[field]}/>
        </label>)}</div>
        <fieldset className="flex flex-wrap items-center gap-x-3 gap-y-2"><legend className="mb-1">同时按住（可留空）</legend>{sprintKeys.map(key => <label key={key} className="flex items-center gap-1"><Checkbox checked={current.keys.includes(key)} onCheckedChange={() => useRouteDraft.getState().toggleSprintKey(point.id, index, key)}/>{key}</label>)}</fieldset>
      </>}
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" disabled={invalid || total >= sprintLimit} onClick={() => { if (useRouteDraft.getState().addSprint(point.id)) select(count) }}>添加 Shift 区间</Button>
        {current && <Button size="sm" variant="ghost" disabled={invalid} onClick={() => useRouteDraft.getState().removeSprint(point.id, index)}>移除此区间</Button>}
      </div>
      {total >= sprintLimit && <p className="text-warning">全线最多 {sprintLimit} 个 Shift 区间。</p>}
      {invalid && <p className="text-warning">请先修正未完成的数值，或按 Esc 取消输入。</p>}
    </div>}
  </details>
}
