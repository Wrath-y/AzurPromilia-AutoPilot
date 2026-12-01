import { useState } from 'react'
import { Section } from '@/components/shell/Panel'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'
import { useTrialDiscoveries } from '@/lib/queries'
import type { RunSummary, TrialTrack } from '@/lib/types'
import { canVisitEvidence, evidenceStamp } from './evidence'
import { EvidenceImage } from './EvidenceImage'

const summaryClass = 'cursor-pointer rounded-sm focus-visible:ring-[3px] focus-visible:ring-ring'

function TrackEvidence({ track }: { track: TrialTrack }) {
  const [selected, setSelected] = useState(String(track.observations[0]?.event_index ?? ''))
  const observation = track.observations.find((item) => String(item.event_index) === selected) ?? track.observations[0]
  if (!observation) return <p className="text-xs text-muted-foreground">没有可展示的来源帧。</p>
  return (
    <div className="mt-3 space-y-3">
      <Select
        aria-label={`轨迹 ${track.track_id} 的来源帧`}
        value={String(observation.event_index)}
        onValueChange={setSelected}
        options={track.observations.map((item) => ({
          value: String(item.event_index),
          label: `${item.frame_id.split(':').at(-1)} · ${item.confirmed ? '原记录时序确认' : '未计入确认'}`,
        }))}
      />
      <p className="break-all text-xs text-muted-foreground">
        {evidenceStamp(observation.observed_at)} · 帧 {observation.frame_id}
      </p>
      <p className="text-xs">
        {observation.confirmed ? '原记录时序确认' : '未计入确认'} · 模型分数{' '}
        {observation.score === null ? '未提供' : observation.score.toFixed(4)}（未校准）
      </p>
      <EvidenceImage
        mid={track.map_id} runId={track.run_id} kind="trial" image={observation.image}
        caption={observation.evidence_kind === 'confirmation' ? '此事件的确认来源截图 · 小地图裁剪' : '此事件的差异截图 · 小地图裁剪'}
      />
      <p className="text-[11px] text-muted-foreground">原记录候选未经人工验真；未定位，不标注世界坐标。</p>
    </div>
  )
}

function TrialTrackRow({ track }: { track: TrialTrack }) {
  const [open, setOpen] = useState(false)
  return (
    <details className="py-3" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className={summaryClass}>
        <span className="text-xs">航线 {track.route_id} · 上下文 {track.epoch} · 轨迹 {track.track_id}</span>
        <span className="mt-1 block text-[11px] text-muted-foreground">
          {track.confirmed_count} 次原记录时序确认 / {track.observation_count} 帧依据
        </span>
      </summary>
      {open && <TrackEvidence track={track} />}
    </details>
  )
}

/** 独立历史试验区域，不进入正式entries、地图选择或统计。 */
export function TrialDiscoverySection({ mid, runs, onVisit }: {
  mid: string
  runs: RunSummary[]
  onVisit: (runId: string) => void
}) {
  const [expanded, setExpanded] = useState(false)
  const query = useTrialDiscoveries(mid, expanded)
  return (
    <Section title="试验发现">
      <details onToggle={(event) => setExpanded(event.currentTarget.open)}>
        <summary className={`${summaryClass} text-xs`}>查看历史模型输出（独立于正式发现统计）</summary>
        {expanded && (
          <div className="mt-3 space-y-3">
            <p className="text-xs leading-relaxed text-muted-foreground">
              这些是旧版模型的历史记录，未经人工确认、分数未校准，不参与正式发现统计；只读取当前数据目录最近8份报告，最多64条轨迹、每条8帧，按会话、地图、航线、上下文和轨迹分组。
            </p>
            <Button size="sm" variant="ghost" disabled={query.isFetching} onClick={() => void query.refetch()}>刷新试验摘要</Button>
            {query.isPending && <p className="text-xs text-muted-foreground">读取试验摘要…</p>}
            {query.error && <p role="alert" className="text-xs text-destructive">试验摘要读取失败{query.data ? '，下方为上次结果' : ''}。</p>}
            {query.data?.truncated && <p className="text-xs text-warning">已按近期与数量上限截取；以下不是完整历史总量。</p>}
            {!!query.data?.unavailable_runs && <p className="text-xs text-warning">{query.data.unavailable_runs} 份试验来源不可读取。</p>}
            {query.data && !query.data.runs.length && <p className="text-xs text-muted-foreground">当前数据目录最近8份报告内没有此地图的试验发现；未搜索更早报告。</p>}
            {query.data?.runs.map((run) => (
              <div key={run.run_id} className="border-t pt-3">
                <p className="break-all text-xs font-medium">{run.mode === 'shadow' ? '同帧对照' : run.mode === 'eggtrial' ? '蛋模型试用' : '未知试验方式'} · {run.run_id}</p>
                {run.status === 'degraded' && <p className="mt-1 text-xs text-warning">CNN 未加载或推理失败，已降级规则识别；本轮不代表模型正常启用。</p>}
                <p className="mt-1 break-all text-[11px] text-muted-foreground"
                  title={`模型 ${run.model?.model_id ?? '未记录'} · ${run.model?.version ?? '未记录'} · 清单 ${run.model?.manifest_sha256 ?? '未记录'}`}>
                  策略 {run.policy_version ?? '未记录'}
                </p>
                <Button size="sm" variant="ghost" className="mt-1"
                  disabled={!canVisitEvidence(run, mid, runs)} onClick={() => onVisit(run.run_id)}>查看会话记录</Button>
                {!run.tracks.length && <p className="mt-2 text-xs text-muted-foreground">没有满足完整处理、接受且时序确认的轨迹。</p>}
                <div className="divide-y">
                  {run.tracks.map((track) => <TrialTrackRow
                    key={`${track.run_id}:${track.map_id}:${track.route_id}:${track.epoch}:${track.track_id}`}
                    track={track}
                  />)}
                </div>
              </div>
            ))}
          </div>
        )}
      </details>
    </Section>
  )
}
