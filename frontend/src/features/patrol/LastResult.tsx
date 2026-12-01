import { useEffect, useRef } from 'react'
import { Tip } from '@/components/ui/tooltip'
import { watchPatrolResultScroll } from '@/lib/patrol-result-scroll'
import { useHealth, useLastPatrolResult } from '@/lib/queries'
import { useUi } from '@/stores/ui'

const labels = { success: '成功', failure: '失败', stopped: '停止', bounded: '受限结束（未完成）', unknown: '未确认' }
const colors = {
  success: 'text-primary',
  failure: 'text-destructive',
  stopped: 'text-muted-foreground',
  bounded: 'text-warning',
  unknown: 'text-warning',
}

/** 溢出时自动往返、阅读时暂停；保留单行全文、键盘横滚与证据提示。 */
export function LastResult() {
  const mid = useUi((state) => state.mapId)
  const reducedMotion = useUi((state) => state.reducedMotion)
  const areaRef = useRef<HTMLDivElement>(null)
  const query = useLastPatrolResult(mid)
  const health = useHealth()
  const result = query.data?.result
  const demo = health.data?.simulate === true
  const source = demo ? '历史报告（当前演示）' : health.data?.simulate === false ? '历史运行报告' : '历史报告（模式未确认）'
  const text = result
    ? `上一轮已结束 · ${labels[result.outcome]} · ${result.map_name} · 航线 ${result.route_ids.join('、') || '未记录'} · ${result.reason} · 用时 ${result.elapsed_seconds === null ? '未记录' : `${Math.round(result.elapsed_seconds)}秒`} · 结束 ${result.finished_at ? new Date(result.finished_at).toLocaleString() : '旧报告未记录'} · ${source} · 运行 ${result.run_id}`
    : query.error
      ? '上一轮结果未确认 · 报告读取失败，请重试'
      : query.isPending
        ? '上一轮结果 · 正在读取报告…'
        : `上一轮结果 · 暂无已结束报告${demo ? '（演示控制不生成巡航结果）' : ''}`
  const detail = query.error ? `${text}：${query.error.message}` : `${text}${query.isError ? '（缓存结果）' : ''}`
  const displayText = query.error && result ? `${text} · 上次读取结果，刷新失败` : text
  useEffect(() => {
    const area = areaRef.current
    if (area) return watchPatrolResultScroll(area, reducedMotion)
  }, [displayText, reducedMotion])
  return (
    <Tip content={detail} side="bottom">
      <div
        ref={areaRef}
        data-patrol-last-result
        role="region"
        aria-label="上一轮巡航结果，可用左右方向键滚动查看完整内容"
        tabIndex={0}
        onKeyDown={(event) => {
          const area = event.currentTarget
          const step = Math.max(80, area.clientWidth * 0.7)
          if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
            event.preventDefault()
            area.scrollLeft += event.key === 'ArrowRight' ? step : -step
          } else if (event.key === 'Home' || event.key === 'End') {
            event.preventDefault()
            area.scrollLeft = event.key === 'Home' ? 0 : area.scrollWidth
          }
        }}
        className={`patrol-result-scroll mb-3 block w-full min-w-0 max-w-full overflow-x-auto whitespace-nowrap rounded-lg border bg-muted/30 px-3 py-2 text-xs focus-visible:ring-[3px] focus-visible:ring-ring ${query.error ? 'text-warning' : result ? colors[result.outcome] : 'text-muted-foreground'}`}
      >
        {displayText}
      </div>
    </Tip>
  )
}
