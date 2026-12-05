import { Badge } from '@/components/ui/badge'
import { Tip } from '@/components/ui/tooltip'
import { formatDuration, formatPatrolError, formatRouteSummary, formatShortTime } from '@/lib/patrol-error'
import { useHealth, useLastPatrolResult } from '@/lib/queries'
import { useUi } from '@/stores/ui'

const labels = { success: '成功', failure: '失败', stopped: '停止', bounded: '受限', unknown: '未确认' }
const tones = {
  success: 'success',
  failure: 'danger',
  stopped: 'neutral',
  bounded: 'warning',
  unknown: 'warning',
} as const

/** 上一轮巡航结果紧凑分列卡片：多行自动换行不截断，保留耗时、时间与短编号便于截图排查。 */
export function LastResult() {
  const mid = useUi((state) => state.mapId)
  const query = useLastPatrolResult(mid)
  const health = useHealth()
  const result = query.data?.result
  const demo = health.data?.simulate === true

  if (!result) {
    const emptyText = query.error
      ? `上一轮结果读取失败：${query.error.message}`
      : query.isPending
        ? '正在读取上一轮巡航报告…'
        : `暂无已结束巡航记录${demo ? '（演示模式不生成结果）' : ''}`
    return (
      <div
        data-patrol-last-result
        role="region"
        aria-label="上一轮巡航结果"
        className={`mb-3 rounded-lg border bg-muted/30 px-3 py-2 text-xs leading-relaxed break-words ${query.error ? 'text-warning' : 'text-muted-foreground'}`}
      >
        {emptyText}
      </div>
    )
  }

  const parsed = formatPatrolError(result.reason)
  const title = result.outcome === 'success' ? '巡航已完成' : parsed.title
  const routeLine = formatRouteSummary(result.map_name, result.route_ids)
  const dur = formatDuration(result.elapsed_seconds)
  const finishClock = formatShortTime(result.finished_at)
  const shortId = result.run_id ? result.run_id.slice(0, 8) : ''
  const metaParts = [finishClock, dur, shortId ? `#${shortId}` : ''].filter(Boolean).join(' · ')
  const fullTip = [
    `状态：${labels[result.outcome]} · ${title}`,
    `线路：${result.map_name} · ${result.route_ids.join('、') || '未记录'}`,
    `详情：${result.reason || '无'}`,
    `耗时：${dur}${result.finished_at ? ` · 结束 ${new Date(result.finished_at).toLocaleString()}` : ''}`,
    `编号：${result.run_id}`,
  ].join('\n')

  return (
    <Tip content={<span className="whitespace-pre-line">{fullTip}</span>} side="bottom">
      <div
        data-patrol-last-result
        role="region"
        aria-label="上一轮巡航结果"
        className={`mb-3 rounded-lg border px-3 py-2 text-xs leading-snug ${
          result.outcome === 'failure'
            ? 'border-destructive/30 bg-destructive/5'
            : result.outcome === 'bounded'
              ? 'border-warning/30 bg-warning/5'
              : 'border-border/70 bg-muted/30'
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex min-w-0 items-center gap-1.5">
            <Badge tone={tones[result.outcome]} className="shrink-0 text-[10px]">
              {labels[result.outcome]}
            </Badge>
            <span className={`font-medium break-words ${result.outcome === 'failure' ? 'text-destructive' : 'text-foreground'}`}>
              {title}
            </span>
          </div>
          {metaParts && (
            <span className="shrink-0 font-mono text-[10px] text-muted-foreground tabular-nums">
              {metaParts}
            </span>
          )}
        </div>
        <div className="mt-1.5 space-y-0.5 text-[11px] leading-relaxed text-muted-foreground">
          <p className="break-words">
            <span className="text-foreground/75">线路：</span>
            {routeLine}
          </p>
          {result.outcome !== 'success' && parsed.cause && (
            <p className={`break-words ${result.outcome === 'failure' ? 'text-destructive/90' : 'text-foreground/85'}`}>
              <span className="text-foreground/75">原因：</span>
              {parsed.cause}
            </p>
          )}
          {result.outcome === 'failure' && parsed.tip && (
            <p className="break-words text-foreground/80">
              <span className="text-foreground/75">建议：</span>
              {parsed.tip}
            </p>
          )}
          {query.error && (
            <p className="break-words text-warning">刷新失败（显示上次缓存）</p>
          )}
        </div>
      </div>
    </Tip>
  )
}
