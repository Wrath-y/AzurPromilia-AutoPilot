import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, Clock, Package, RefreshCw, Route, Save, Search, Sliders, Sprout, Trash2 } from 'lucide-react'
import { Panel } from '@/components/shell/Panel'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Segmented } from '@/components/ui/segmented'
import { api } from '@/lib/api'
import { confirmAction } from '@/lib/dialogs'
import type { GatherConfig } from '@/lib/types'
import { useUi } from '@/stores/ui'

type GatherTab = 'items' | 'records' | 'areas'
type RoiField = 'interact_roi' | 'loot_roi'

function formatTime(iso?: string) {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return `${date.getMonth() + 1}/${date.getDate()} ${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`
}

export function GatheringPanel() {
  const mid = useUi(s => s.mapId)
  const setPage = useUi(s => s.setPage)
  const qc = useQueryClient()
  const [tab, setTab] = useState<GatherTab>('items')
  const [scope, setScope] = useState<'map' | 'all'>('map')
  const [search, setSearch] = useState('')
  const [notice, setNotice] = useState<{ tone: 'info' | 'error'; text: string } | null>(null)

  const query = useQuery({
    queryKey: ['gathering', scope === 'map' ? mid : 'all'],
    queryFn: () => api.gathering(scope === 'map' ? mid : undefined),
    staleTime: 5_000,
  })

  const [form, setForm] = useState<GatherConfig | null>(null)
  useEffect(() => {
    if (query.data?.config) setForm(query.data.config)
  }, [query.data?.config])

  const saveConfig = useMutation({
    mutationFn: (patch: Partial<GatherConfig>) => api.setGatheringConfig(patch),
    onSuccess: (res) => {
      setForm(res.config)
      setNotice({ tone: 'info', text: '采集识别区域已保存并标记为已校准。' })
      void qc.invalidateQueries({ queryKey: ['gathering'] })
    },
    onError: (err) => setNotice({ tone: 'error', text: err instanceof Error ? err.message : '保存失败。' }),
  })

  const clearRecords = useMutation({
    mutationFn: () => api.clearGatheringRecords(),
    onSuccess: () => {
      setNotice({ tone: 'info', text: '已清空采集记录。' })
      void qc.invalidateQueries({ queryKey: ['gathering'] })
    },
    onError: (err) => setNotice({ tone: 'error', text: err instanceof Error ? err.message : '清空失败。' }),
  })

  const summary = query.data?.summary
  const config = query.data?.config
  const readonly = query.data?.readonly === true

  const filteredItems = useMemo(() => {
    const items = summary?.by_item ?? []
    const q = search.trim().toLowerCase()
    return q ? items.filter(row => row.item.toLowerCase().includes(q)) : items
  }, [summary?.by_item, search])

  const updateRoi = (field: RoiField, index: number, raw: string) => {
    const value = Number(raw)
    if (!Number.isFinite(value)) return
    setForm(prev => {
      if (!prev) return prev
      const next = [...prev[field]] as [number, number, number, number]
      next[index] = Math.round(value)
      return { ...prev, [field]: next }
    })
  }

  return (
    <Panel
      title="采集成果"
      subtitle={
        <span className="inline-flex items-center gap-1.5">
          {config?.calibrated ? (
            <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
              <CheckCircle2 className="size-3" />识别区域已校准
            </span>
          ) : (
            <span className="text-warning">识别区域待实测校准</span>
          )}
        </span>
      }
      actions={
        <Button size="icon-sm" variant="ghost" aria-label="刷新采集统计" title="刷新" onClick={() => void query.refetch()}>
          <RefreshCw className="size-3.5" />
        </Button>
      }
      scrollBody={false}
    >
      <div className="flex min-h-0 flex-1 flex-col gap-3 px-4 pb-4">
        <div className="grid grid-cols-3 gap-2">
          <div className="rounded-xl border border-border/60 bg-muted/25 px-3 py-2">
            <div className="text-[11px] text-muted-foreground">采集次数</div>
            <div className="mt-0.5 font-mono text-lg font-semibold tabular-nums">{summary?.total_actions ?? 0}</div>
          </div>
          <div className="rounded-xl border border-border/60 bg-muted/25 px-3 py-2">
            <div className="text-[11px] text-muted-foreground">收获种类</div>
            <div className="mt-0.5 font-mono text-lg font-semibold tabular-nums">{summary?.unique_items ?? 0}</div>
          </div>
          <div className="rounded-xl border border-border/60 bg-muted/25 px-3 py-2">
            <div className="text-[11px] text-muted-foreground">总收获数</div>
            <div className="mt-0.5 font-mono text-lg font-semibold text-emerald-700 tabular-nums dark:text-emerald-400">{summary?.total_items ?? 0}</div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Segmented
            aria-label="采集页面切换"
            className="flex-1"
            value={tab}
            onValueChange={value => { setTab(value as GatherTab); setNotice(null) }}
            options={[
              { value: 'items', label: '收获统计' },
              { value: 'records', label: '采集记录' },
              { value: 'areas', label: '识别区域' },
            ]}
          />
          {tab !== 'areas' && (
            <Segmented
              aria-label="地图范围"
              className="w-fit [&_button]:px-2 [&_button]:text-[11px]"
              value={scope}
              onValueChange={value => setScope(value as 'map' | 'all')}
              options={[
                { value: 'map', label: '本图' },
                { value: 'all', label: '全部' },
              ]}
            />
          )}
        </div>

        {notice && (
          <p
            role={notice.tone === 'error' ? 'alert' : 'status'}
            className={notice.tone === 'error'
              ? 'rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive'
              : 'rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-xs text-emerald-700 dark:text-emerald-400'}
          >
            {notice.text}
          </p>
        )}

        {tab === 'items' && (
          <div className="flex min-h-0 flex-1 flex-col gap-2">
            {(summary?.by_item.length ?? 0) > 0 && (
              <div className="relative">
                <Search className="pointer-events-none absolute top-2.5 left-2.5 size-3.5 text-muted-foreground" />
                <Input
                  className="h-8 pl-8 text-xs"
                  placeholder="搜索采集物名称…"
                  value={search}
                  onChange={e => setSearch(e.target.value)}
                />
              </div>
            )}
            <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-0.5">
              {filteredItems.length === 0 ? (
                <div className="rounded-2xl border border-dashed border-border/80 bg-muted/15 px-4 py-8 text-center">
                  <Sprout className="mx-auto size-8 text-emerald-600/70 dark:text-emerald-400/70" />
                  <p className="mt-2.5 text-sm font-medium">暂无采集收获</p>
                  <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                    在线路页选中任意航点，勾选「到达后按 F 采集」并填写时长，即可串成采集路线。
                  </p>
                  <div className="mt-3 flex justify-center gap-2">
                    <Button size="sm" variant="outline" onClick={() => void setPage('routes')}>
                      <Route className="size-3.5" />前往线路页
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => setTab('areas')}>
                      <Sliders className="size-3.5" />校准识别区域
                    </Button>
                  </div>
                </div>
              ) : (
                filteredItems.map(row => (
                  <div key={row.item} className="flex items-center justify-between gap-2 rounded-xl border border-border/60 bg-card px-3 py-2">
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <Package className="size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
                        <span className="truncate text-sm font-medium">{row.item}</span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-muted-foreground">
                        采集 {row.actions} 次 · 最近 {formatTime(row.last_at)}
                      </div>
                    </div>
                    <span className="rounded-full bg-emerald-500/12 px-2.5 py-0.5 font-mono text-xs font-semibold text-emerald-700 tabular-nums dark:text-emerald-400">
                      ×{row.total_count}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {tab === 'records' && (
          <div className="flex min-h-0 flex-1 flex-col gap-2">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>最近 {summary?.recent.length ?? 0} 条采集记录</span>
              {(summary?.recent.length ?? 0) > 0 && !readonly && (
                <Button
                  size="sm"
                  variant="ghost"
                  className="h-7 px-2 text-xs text-destructive"
                  disabled={clearRecords.isPending}
                  onClick={async () => {
                    if (await confirmAction('确认清空全部采集统计与记录？此操作不可撤销。')) clearRecords.mutate()
                  }}
                >
                  <Trash2 className="size-3.5" />清空记录
                </Button>
              )}
            </div>
            <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-0.5">
              {(summary?.recent.length ?? 0) === 0 ? (
                <p className="py-10 text-center text-xs text-muted-foreground">暂无采集执行记录。</p>
              ) : (
                summary!.recent.map(rec => (
                  <div key={rec.id} className="rounded-xl border border-border/60 bg-card px-3 py-2 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium">{rec.route_name || rec.route_id || '未命名线路'}{rec.waypoint_name ? ` · ${rec.waypoint_name}` : ''}</span>
                      <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-muted-foreground">
                        <Clock className="size-3" />{formatTime(rec.timestamp)}
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5">
                      {!rec.prompt_found ? (
                        <span className="rounded bg-warning/15 px-1.5 py-0.5 text-[11px] text-warning">未检测到 F 交互提示</span>
                      ) : rec.items.length > 0 ? (
                        rec.items.map((it, idx) => (
                          <span key={idx} className="rounded-full bg-emerald-500/12 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-400">
                            {it.item} ×{it.count}
                          </span>
                        ))
                      ) : (
                        <span className="text-[11px] text-muted-foreground">已按 F 采集 {rec.gather_seconds}s（未识别到收获文字）</span>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {tab === 'areas' && form && (
          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-0.5 text-xs">
            <p className="rounded-xl border border-border/60 bg-muted/25 px-3 py-2 leading-relaxed text-muted-foreground">
              以下坐标基于 1920×1080 游戏画面（左上角 x1, y1 到右下角 x2, y2）。测好实际位置后填在这里保存即可生效。
            </p>
            <div className="space-y-1.5 rounded-xl border border-border/60 bg-card p-3">
              <div className="font-medium">交互提示区域（识别文字 &quot;{form.prompt_text}&quot;）</div>
              <div className="grid grid-cols-4 gap-1.5">
                {(['x1', 'y1', 'x2', 'y2'] as const).map((label, i) => (
                  <label key={label} className="text-[10px] text-muted-foreground">{label}
                    <Input type="number" className="h-7 text-xs" value={form.interact_roi[i]} onChange={e => updateRoi('interact_roi', i, e.target.value)} />
                  </label>
                ))}
              </div>
            </div>
            <div className="space-y-1.5 rounded-xl border border-border/60 bg-card p-3">
              <div className="font-medium">左侧收获数量区域</div>
              <div className="grid grid-cols-4 gap-1.5">
                {(['x1', 'y1', 'x2', 'y2'] as const).map((label, i) => (
                  <label key={label} className="text-[10px] text-muted-foreground">{label}
                    <Input type="number" className="h-7 text-xs" value={form.loot_roi[i]} onChange={e => updateRoi('loot_roi', i, e.target.value)} />
                  </label>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2 rounded-xl border border-border/60 bg-card p-3">
              <label className="text-[10px] text-muted-foreground">交互按键
                <Input className="h-7 text-xs" maxLength={12} value={form.interact_key} onChange={e => setForm({ ...form, interact_key: e.target.value })} />
              </label>
              <label className="text-[10px] text-muted-foreground">提示匹配文字
                <Input className="h-7 text-xs" maxLength={24} value={form.prompt_text} onChange={e => setForm({ ...form, prompt_text: e.target.value })} />
              </label>
              <label className="text-[10px] text-muted-foreground">默认采集时长(秒)
                <Input type="number" step={0.5} min={0.1} max={30} className="h-7 text-xs" value={form.default_gather_seconds} onChange={e => setForm({ ...form, default_gather_seconds: Number(e.target.value) })} />
              </label>
              <label className="text-[10px] text-muted-foreground">收获读取延迟(秒)
                <Input type="number" step={0.1} min={0.1} max={5} className="h-7 text-xs" value={form.loot_read_delay} onChange={e => setForm({ ...form, loot_read_delay: Number(e.target.value) })} />
              </label>
            </div>
            <Button
              size="sm"
              className="w-full"
              disabled={readonly || saveConfig.isPending}
              onClick={() => saveConfig.mutate(form)}
            >
              <Save className="size-3.5" />保存识别区域设置
            </Button>
          </div>
        )}
      </div>
    </Panel>
  )
}
