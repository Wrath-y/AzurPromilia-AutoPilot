import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { checkPlayback, useConfigPending, useConfigSchema } from '@/lib/queries'
import { routeKind } from '@/lib/route-departure'
import type { PlaybackCheck, Route } from '@/lib/types'

const fmt = (n: number) => Number(n.toFixed(3)).toString()

export function combinePlaybackIssues(data: PlaybackCheck): string[] {
  return [...new Set([...(data.issues ?? []), ...(data.follow_issues ?? [])].filter(Boolean))]
}

export function isPlaybackRunnable(data: PlaybackCheck): boolean {
  return data.valid && data.follow_valid !== false && combinePlaybackIssues(data).length === 0
}

/** 自动对当前录制线路做巡航前预检；切图/改速度/修改草稿后自动重检，有阻断问题直接高亮提示。 */
export function PlaybackStatus({ mid, revision, route, editing }: { mid: string; revision?: string; route: Route; editing: boolean }) {
  const config = useConfigSchema(), pending = useConfigPending()
  const items = config.data?.categories?.flatMap(c => c.items)
  const air = items?.find(i => i.key === '飞行速度(单位)')?.value
  const ground = items?.find(i => i.key === '地面速度(单位)')?.value
  const scale = items?.find(i => i.key === '米↔单位换算')?.value
  const background = items?.find(i => i.key === '后台运行（实验）')?.value
  const taskMap = config.data?.map_id
  const ready = !!revision && !editing && !pending && !config.isError && config.data?.ready
  const [nonce, setNonce] = useState(0)
  const request = useMemo(() => ({ mid, route, revision, air, ground, scale, background, taskMap, ready, nonce }), [mid, route, revision, air, ground, scale, background, taskMap, ready, nonce])
  const [reply, setReply] = useState<{ request: typeof request; data?: PlaybackCheck; error?: string }>()
  useEffect(() => {
    if (!request.ready) return
    const ctl = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const data = await checkPlayback(request.mid, request.route, ctl.signal)
        if (ctl.signal.aborted) return
        if (data.ok !== true || data.map_revision !== request.revision || data.mode !== routeKind(request.route) || typeof data.valid !== 'boolean' || !Array.isArray(data.issues))
          throw new Error('检查回执与当前地图或航线不符。')
        setReply({ request, data })
      } catch (e) { if (!ctl.signal.aborted) setReply({ request, error: e instanceof Error ? e.message : '无法读取检查结果。' }) }
    }, 220)
    return () => { clearTimeout(timer); ctl.abort() }
  }, [request])
  const current = reply?.request === request ? reply : undefined, data = current?.data
  const checking = request.ready && !current
  const issues = data ? combinePlaybackIssues(data) : []
  const runnable = !!data && isPlaybackRunnable(data)
  const blocked = (!!data && !runnable) || !!current?.error

  if (blocked) {
    return <div className="min-w-0 px-4 pb-2 text-xs" role="alert">
      <div className="rounded-xl border border-destructive/35 bg-destructive/10 px-3 py-2 text-destructive">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 font-medium"><AlertTriangle className="size-3.5 shrink-0" />暂无法巡航{issues.length ? `（${issues.length} 项问题）` : ''}</span>
          <Button size="sm" variant="ghost" className="h-6 px-1.5 text-[11px] text-destructive hover:bg-destructive/10" disabled={!ready || checking} onClick={() => setNonce(n => n + 1)}><RefreshCw className="size-3" />重检</Button>
        </div>
        {!!issues.length && <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-[11px] leading-relaxed">{issues.map((issue, i) => <li key={i}>{issue}</li>)}</ul>}
        {current?.error && <p className="mt-1 text-[11px]">{current.error}</p>}
      </div>
    </div>
  }

  return <div className="min-w-0 px-4 pb-2 text-xs">
    <div className="flex items-center justify-between gap-2 rounded-xl border border-border/60 bg-muted/30 px-2.5 py-1.5">
      <div className="min-w-0 flex-1 truncate" aria-live="polite">
        {runnable ? (
          <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700 dark:text-emerald-400">
            <CheckCircle2 className="size-3.5 shrink-0" />
            <span>检查通过</span>
            <span className="truncate font-normal text-muted-foreground">{data.departure ?? '已就绪'}{data.duration != null ? ` · ${fmt(data.duration)} 秒` : ''}</span>
          </span>
        ) : (
          <span className="text-muted-foreground">{checking ? '正在检查巡航条件…' : editing ? '完成输入后自动检查' : '等待配置就绪…'}</span>
        )}
      </div>
      <Button size="sm" variant="ghost" className="h-6 shrink-0 px-1.5 text-[11px] text-muted-foreground" disabled={!ready || checking} onClick={() => setNonce(n => n + 1)}><RefreshCw className="size-3" />重检</Button>
    </div>
  </div>
}
