import { useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import type { Route, RouteIssue } from '@/lib/types'
import { numericLabel } from '@/lib/numeric-edit'
import { numericProblems, useRouteDraft } from '@/stores/routeDraft'

/** 只展示当前草稿的具体问题，不将错误导入文档的索引套到原有航线上。 */
export function RouteProblems({
  route,
  issues,
  locate,
}: {
  route: Route | null
  issues: RouteIssue[]
  locate: (id: string, field?: string) => void
}) {
  const edits = useRouteDraft((state) => state.numericEdits)
  const pending = numericProblems(edits, route)
  const [open, setOpen] = useState(false)
  // 定位时焦点要落到问题输入框；关闭浮层时不能再被 Radix 还给触发按钮。
  const locating = useRef(false)
  const count = pending.length + issues.length
  if (!count) return null
  const go = (id: string, field?: string) => {
    locating.current = true
    setOpen(false)
    locate(id, field)
  }
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button size="sm" variant="ghost" className="h-7 px-2 text-xs text-destructive" aria-label="查看航线问题">
          问题 {count}
        </Button>
      </PopoverTrigger>
      <PopoverContent
        aria-label="航线问题"
        className="max-h-[65vh] w-[350px] overflow-y-auto"
        onCloseAutoFocus={(event) => {
          if (locating.current) event.preventDefault()
          locating.current = false
        }}
      >
        <h3 className="mb-2 text-sm font-semibold">请修正问题后再保存</h3>
        {issues.length > 0 && (
          <p className="mb-2 text-[11px] text-muted-foreground">按严格校验顺序定位首个阻断问题，修正后请再次检查。</p>
        )}
        {pending.map((problem) => (
          <div key={problem.key} data-route-problem-code="numeric_input" className="border-t py-2 text-xs">
            <p>
              航点 {(route?.waypoints.findIndex((point) => point.id === problem.pointId) ?? -1) + 1} ·{' '}
              {numericLabel(problem.field)}：{problem.message}
            </p>
            <div className="mt-2 flex gap-2">
              <Button size="sm" variant="outline" onClick={() => go(problem.pointId, problem.field)}>
                定位航点
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  useRouteDraft.getState().cancelNumeric(problem.key)
                  go(problem.pointId, problem.field)
                }}
              >
                取消此输入
              </Button>
            </div>
          </div>
        ))}
        {issues.map((issue, index) => {
          const pointId =
            issue.waypoint_id ??
            (issue.waypoint_index !== undefined ? route?.waypoints[issue.waypoint_index]?.id : undefined)
          return (
            <div key={`${issue.code}:${index}`} data-route-problem-code={issue.code} className="border-t py-2 text-xs">
              <p>{issue.message}</p>
              <Button
                size="sm"
                variant="outline"
                className="mt-2"
                disabled={!pointId}
                onClick={() => pointId && go(pointId, issue.field)}
              >
                定位问题航点
              </Button>
            </div>
          )
        })}
      </PopoverContent>
    </Popover>
  )
}
