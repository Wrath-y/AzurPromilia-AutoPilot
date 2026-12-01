import { useState } from 'react'
import { MapPin } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import type { MapGeometry } from '@/lib/types'
import { useRouteDraft } from '@/stores/routeDraft'

/** 次要新增工具不挤占时间线；显式提交后关闭浮层并就地选中新点。 */
export function WaypointTools({ geometry, disabled = false }: { geometry?: MapGeometry; disabled?: boolean }) {
  const draft = useRouteDraft()
  const [open, setOpen] = useState(false)
  const [anchor, setAnchor] = useState('')
  const [x, setX] = useState('')
  const [y, setY] = useState('')
  const [error, setError] = useState('')
  const anchors = geometry ? (['teleport', 'boss'] as const).flatMap((kind) =>
    (kind === 'teleport' ? geometry.teleports : geometry.bosses).map(({ name, x, y }) => ({
      name: `${kind === 'teleport' ? 'TP' : 'Boss'} · ${name}`, x, y,
      departure_ref: { map_id: geometry.id, kind, x, y },
    })),
  ) : []
  const ref = draft.route?.waypoints[0]?.departure_ref
  const active = ref && anchors.find(a=>a.departure_ref.kind===ref.kind && a.departure_ref.map_id===ref.map_id && a.x===ref.x && a.y===ref.y)
  const label = active?.name ?? (ref ? `目录起点待核对 (${ref.x}, ${ref.y})` : '未指定 TP')
  const add = (afterSelected: boolean) => {
    if (disabled || draft.saving) return
    if (!x.trim() || !y.trim() || !draft.insertPoint({ x: Number(x), y: Number(y) }, afterSelected)) {
      setError('请输入有效的有限世界坐标（X / Y）。')
      return
    }
    setError('')
    setOpen(false)
  }
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button
          size="sm"
          variant="outline"
          aria-label={`设置出发点：${label}`}
          className="h-6 min-w-0 max-w-[140px] gap-1 px-1.5 text-[11px]"
          title={`设置首点 / 精确坐标新增 · ${label}`}
          disabled={disabled || !draft.route}
        >
          <MapPin className="size-3 shrink-0" /><span className="truncate">{label}</span>
        </Button>
      </PopoverTrigger>
      <PopoverContent side="top" aria-label="起点与精确加点" className="max-h-[70vh] w-[min(360px,calc(100vw-20px))] overflow-y-auto">
        <h2 className="mb-3 text-sm font-semibold">起点与精确加点</h2>
        <fieldset disabled={disabled || draft.saving} className="space-y-3">
          <p className="text-xs text-muted-foreground">选择本图 TP / Boss 作为传送出发点。从实测落点出发，不飞回目录图标；原有必达航点保留。</p>
          <div className="flex gap-2">
            <Select
              aria-label="TP或Boss起点"
              className="min-w-0 flex-1"
              value={anchor}
              placeholder="选择本图起点"
              onValueChange={setAnchor}
              options={anchors.map((point, index) => ({ value: String(index), label: point.name }))}
            />
            <Button
              size="sm"
              variant="outline"
              disabled={!anchors[Number(anchor)] || anchor === ''}
              onClick={() => {
                draft.setStart(anchors[Number(anchor)])
                setOpen(false)
              }}
            >
              设为首点
            </Button>
          </div>
          {!draft.route?.input_track && <div className="border-t pt-3">
            <p className="mb-2 text-xs text-muted-foreground">新增航点坐标（不是修改当前点）</p>
            <div className="grid grid-cols-2 gap-2">
              <Input
                aria-label="新增航点X"
                type="number"
                step="any"
                placeholder="世界 X"
                value={x}
                onChange={(event) => setX(event.target.value)}
              />
              <Input
                aria-label="新增航点Y"
                type="number"
                step="any"
                placeholder="世界 Y"
                value={y}
                onChange={(event) => setY(event.target.value)}
              />
            </div>
            <div className="mt-2 flex gap-2">
              <Button size="sm" variant="outline" onClick={() => add(false)}>
                追加航点
              </Button>
              <Button size="sm" variant="outline" disabled={!draft.selected} onClick={() => add(true)}>
                选中后插入
              </Button>
            </div>
          </div>
          }
          {error && (
            <p role="alert" className="text-xs text-destructive">
              {error}
            </p>
          )}
        </fieldset>
      </PopoverContent>
    </Popover>
  )
}
