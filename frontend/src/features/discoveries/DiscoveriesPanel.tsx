import { confirmAction } from '@/lib/dialogs'
import { api } from '@/lib/api'
import { MapReadinessPanel } from '@/components/shell/MapReadinessPanel'
import { useMapReadiness } from '@/lib/queries'
import { useEffect, useRef, useState } from 'react'
import { useEngine } from '@/stores/engine'
import { isTaskActive } from '@/lib/patrol-state'
import { Copy, Download, ShieldQuestion } from 'lucide-react'
import { Panel } from '@/components/shell/Panel'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { isFresh, located } from '@/features/map/data'
import { mapController } from '@/features/map/controller'
import { SpeciesPortrait } from '@/features/map/portraits'
import { useDiscoveryReviews, useDismiss, useEggs, useGeometry, useHealth, useSetDiscoveryReview, useSightings, useViewer } from '@/lib/queries'
import type { Discovery, HabitatSpecies, Spawn } from '@/lib/types'
import { cn } from '@/lib/utils'
import { useUi } from '@/stores/ui'
import { useRefreshCycle } from '@/lib/useRefreshCycle'
import { DiscoveryEvidence } from './DiscoveryEvidence'
import { EvidenceImage, extractOverlayFromRecord } from './EvidenceImage'
import { TrialDiscoverySection } from './TrialDiscoverySection'
import { FixedEggCatalogSection } from './FixedEggCatalogSection'
import { classificationLabel, discoveryKey, evidenceRecords, excludedEvidence, type EvidenceTarget } from './evidence'

const stamp = (value: number | null) =>
  value == null ? '' : new Date(value * 1000).toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' })

/** 计算北京时间每日 04:00 刷新过期状态（仅用于特殊奇波；奇波蛋无过期限制）。 */
function specialKiboExpiry(lastSeenSec: number | null): { expired: boolean; label: string } {
  if (lastSeenSec == null || !Number.isFinite(lastSeenSec)) {
    return { expired: false, label: '时间未知' }
  }
  const BJT_OFFSET_MS = 8 * 3600 * 1000
  const DAY_MS = 24 * 3600 * 1000
  const seenBjtMs = lastSeenSec * 1000 + BJT_OFFSET_MS
  const dayStartBjtMs = Math.floor(seenBjtMs / DAY_MS) * DAY_MS
  const fourAmSameDayBjtMs = dayStartBjtMs + 4 * 3600 * 1000
  const expiresAtBjtMs = seenBjtMs < fourAmSameDayBjtMs ? fourAmSameDayBjtMs : fourAmSameDayBjtMs + DAY_MS
  const expiresAtUtcMs = expiresAtBjtMs - BJT_OFFSET_MS
  const nowMs = Date.now()
  if (nowMs >= expiresAtUtcMs) {
    return { expired: true, label: '已过期' }
  }
  const remainMin = Math.max(1, Math.floor((expiresAtUtcMs - nowMs) / 60000))
  const h = Math.floor(remainMin / 60)
  const m = remainMin % 60
  return { expired: false, label: h > 0 ? `${h}小时${m}分后过期` : `${m}分钟后过期` }
}

/** 按定位坐标匹配最近奇波刷新点，返回该点位可能刷新的奇波物种头像列表。 */
function nearbyPossibleSpecies(pos: [number, number] | null, spawns: Spawn[] | undefined): HabitatSpecies[] {
  if (!pos || !spawns?.length) return []
  let best: Spawn | null = null
  let bestDist = 110
  for (const sp of spawns) {
    if (!sp.habitat?.species?.length) continue
    const d = Math.hypot(sp.x - pos[0], sp.y - pos[1])
    if (d <= bestDist) {
      bestDist = d
      best = sp
    }
  }
  if (!best?.habitat?.species?.length) return []
  const seen = new Set<string>()
  return best.habitat.species.filter((s) => {
    const low = (s.name ?? '').trim().toLowerCase()
    if (!low || low === 'special' || low === 'special_kibo' || low === 'egg') return false
    const k = `${s.species_id}:${s.portrait_key}`
    if (seen.has(k)) return false
    seen.add(k)
    return true
  })
}

const isFinitePair = (value: unknown): value is [number, number] =>
  Array.isArray(value) && value.length === 2 && value.every((v) => typeof v === 'number' && Number.isFinite(v))

const estimatedPoint = (item: Discovery): [number, number] | null =>
  isFinitePair(item.estimated_position)
    ? item.estimated_position
    : isFinitePair(item.player_pose)
      ? item.player_pose
      : isFinitePair(item.estimated_player_pose)
        ? item.estimated_player_pose
        : null

export function DiscoveriesPanel() {
  const mid = useUi((s) => s.mapId)
  const experimentalUnlocked = useUi((s) => s.experimentalUnlocked)
  const mapContext = useMapReadiness(mid)
  const refreshCycle = useRefreshCycle()
  const sightings = useSightings(mid)
  const eggs = useEggs(mid)
  const viewer = useViewer(mid, null)
  const geometry = useGeometry(mid)
  const health = useHealth()
  const dismiss = useDismiss(mid)
  const reviewsQuery = useDiscoveryReviews(mid)
  const setReview = useSetDiscoveryReview(mid)
  const reviews = reviewsQuery.data?.reviews ?? {}
  const reviewLocked = health.data?.readonly !== false || setReview.isPending
  const selected = useUi((state) => state.discoverySelection)
  const setSelected = useUi((state) => state.selectDiscovery)
  const [message, setMessage] = useState('')
  const [exportMode, setExportMode] = useState(false)
  const [selectedExportKeys, setSelectedExportKeys] = useState<string[]>([])
  const [exportingProgress, setExportingProgress] = useState<string | null>(null)
  const [kindFilter, setKindFilter] = useState<'all' | 'sightings' | 'eggs' | 'suspected'>('all')
  const [previewKey, setPreviewKey] = useState<string | null>(null)
  const [hoverPreviewKey, setHoverPreviewKey] = useState<string | null>(null)

  const toggleExportKey = (key: string) => {
    setSelectedExportKeys((prev) => (prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]))
  }

  const handleBatchExport = async (items: EvidenceTarget[]) => {
    if (exportingProgress) return
    const runIds = [...new Set(
      items
        .filter(({ item, kind }) => selectedExportKeys.includes(`${kind}:${item.group_id ?? item.ref}`))
        .map(({ item }) => String(item.evidence_run_id ?? item.run_id ?? '').trim())
        .filter(Boolean),
    )]
    if (!runIds.length) {
      setMessage('请先勾选至少一条包含任务编号的发现记录。')
      return
    }
    setMessage('')
    let ok = 0
    let lastFile = ''
    try {
      for (let i = 0; i < runIds.length; i++) {
        const rid = runIds[i]
        setExportingProgress(`${i + 1}/${runIds.length}`)
        const res = await api.exportDiagnostics({ run_id: rid, open_folder: i === runIds.length - 1 })
        ok += 1
        if (res.filename) lastFile = res.filename
      }
      setMessage(
        runIds.length === 1
          ? `已导出任务 #${runIds[0].slice(0, 8)} 识别证据包：${lastFile || '已打开所在目录'}`
          : `已批量导出 ${ok} 轮任务的识别证据包，已打开所在目录。`,
      )
      setExportMode(false)
      setSelectedExportKeys([])
    } catch (err) {
      setMessage(`导出失败（已完成 ${ok}/${runIds.length}）：${err instanceof Error ? err.message : '请稍后重试'}`)
    } finally {
      setExportingProgress(null)
    }
  }

  const busy = useEngine((state) => !state.connected || isTaskActive(state.snapshot))
  const [confirming, setConfirming] = useState(false)
  const context = useRef({ mid, sightings: sightings.data, eggs: eggs.data })
  if (context.current.mid !== mid || context.current.sightings !== sightings.data || context.current.eggs !== eggs.data)
    context.current = { mid, sightings: sightings.data, eggs: eggs.data }
  useEffect(() => {
    setMessage('')
  }, [mid])
  const locked = busy || health.data?.readonly !== false || dismiss.isPending || confirming

  const entries: EvidenceTarget[] = [
    ...(sightings.data?.groups ?? []).map((item) => ({ item, kind: 'sightings' as const, excluded: false })),
    ...(eggs.data?.groups ?? []).map((item) => ({ item, kind: 'eggs' as const, excluded: false })),
  ].sort((a, b) => (b.item.last_seen ?? 0) - (a.item.last_seen ?? 0))
  const pendingEntries: EvidenceTarget[] = (eggs.data?.pending ?? [])
    .map((item) => ({ item, kind: 'eggs' as const, excluded: false }))
  const displayed = [...entries, ...pendingEntries]
    .sort((a, b) => {
      const aLoc = located(a.item) ? 1 : 0
      const bLoc = located(b.item) ? 1 : 0
      if (aLoc !== bLoc) return bLoc - aLoc
      return (b.item.last_seen ?? 0) - (a.item.last_seen ?? 0)
    })
  const excluded = excludedEvidence(sightings.data, eggs.data).filter(({ item }) => item.map_id === mid)
  // 疑似点位：只收未定位/被分类排除/CNN 疑似/未知闪烁/临近 Boss 的记录，
  // 已定位且正常显示在发现档案里的目标不重复列出。
  const suspectedRecords = (sightings.data?.sightings ?? [])
    .filter((item) => {
      if (item.map_id !== mid || item.dismissed || item.suspected !== true) return false
      if (item.classification === 'egg' || item.classification === 'puzzle' || item.classification === 'background') return false
      return item.discovery_state === 'unlocated'
        || Boolean(item.boss_suspect)
        || item.classification === 'special_kibo_suspected'
        || item.classification === 'unknown_flashing'
    })
    .sort((a, b) => (b.last_seen ?? 0) - (a.last_seen ?? 0))
  useEffect(() => {
    if (kindFilter === 'suspected' && !suspectedRecords.length) setKindFilter('all')
  }, [kindFilter, suspectedRecords.length])
  const active = [...displayed, ...excluded].find(
    ({ item, kind, excluded: isExcluded }) => discoveryKey(kind, item, isExcluded) === selected,
  )
  const error = sightings.error ?? eggs.error ?? dismiss.error
  const apply = async (kind: 'sightings' | 'eggs', refs: string[], action: 'dismiss' | 'restore', suspected = false) => {
    const unique = [...new Set(refs)]
    if (locked || !unique.length) return
    const origin = context.current
    const source = kind === 'eggs' ? origin.eggs : origin.sightings
    setConfirming(true)
    try {
      if (
        !(await confirmAction(
          suspected
            ? '确认删除这条疑似点位记录？原始截图和记录文件会保留，可在“列表管理 → 恢复”中找回。'
            : `确认${action === 'restore' ? '恢复' : '清空（可恢复）'}当前地图的${unique.length}条${kind === 'eggs' ? '奇波蛋' : '特殊奇波'}观测记录？原始文件和截图不会被删除。`,
        ))
      )
        return
      if (
        useUi.getState().mapId !== mid ||
        context.current !== origin ||
        (kind === 'eggs' ? context.current.eggs : context.current.sightings) !== source
      ) {
        setMessage('地图或发现数据已变化，请重新确认。')
        return
      }
      const result = await dismiss.mutateAsync({ kind, refs: unique, action })
      if (useUi.getState().mapId !== mid) return
      setMessage(suspected
        ? `已删除${result.changed}条疑似点位记录，可在列表管理中恢复。`
        : `已${action === 'restore' ? '恢复' : '清空'}${result.changed}条观测记录，原始证据保留，可恢复。`)
      setSelected(null)
    } catch {
      /* 错误由mutation显示，保留原选择供重试。 */
    } finally {
      setConfirming(false)
    }
  }

  const act = () =>
    active && apply(active.kind, active.item.members?.map((member) => member.ref) ?? [active.item.ref], 'dismiss')

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      setMessage('已复制。')
    } catch {
      setMessage('复制失败，请检查剪贴板权限；可从原始JSON选择复制。')
    }
  }

  const onVisit = async (runId: string) => {
    await useUi.getState().setPage('history')
    if (useUi.getState().page === 'history' && useUi.getState().mapId === mid)
      useUi.getState().setRunId(runId)
  }

  if (!mapContext.ready) return <MapReadinessPanel title="发现" context={mapContext} />

  const sightingsCount = displayed.filter((e) => e.kind === 'sightings').length
  const eggsCount = displayed.filter((e) => e.kind === 'eggs').length
  const filteredDisplayed = kindFilter === 'suspected' ? []
    : kindFilter === 'all' ? displayed : displayed.filter((e) => e.kind === kindFilter)
  // 疑似点位按现有发现卡样式展示：把单条原始记录补成感知批次形状，不另画组件。
  const suspectedEntries: EvidenceTarget[] = suspectedRecords.map((item) => ({
    item: { ...item, group_kind: 'sensing_batch', member_count: 1, suspected_review: true },
    kind: 'sightings',
    excluded: false,
  }))
  const activeCards = kindFilter === 'suspected'
    ? suspectedEntries
    : filteredDisplayed.filter(({ item, kind }) => !reviews[`${kind}:${item.group_id ?? item.ref}`])
  const archivedCards = displayed.filter(({ item, kind }) => Boolean(reviews[`${kind}:${item.group_id ?? item.ref}`]))

  const handleReview = async (key: string, status: 'captured' | 'false_positive' | 'active') => {
    if (reviewLocked) return
    try {
      await setReview.mutateAsync({ key, status })
      setMessage(status === 'captured' ? '已标记为已捕获并归档。' : status === 'false_positive' ? '已标记为误报并归档。' : '已取消归档，恢复到发现列表。')
    } catch {
      /* 错误由 mutation 提示 */
    }
  }

  const exportableKeys = [...new Set(
    displayed
      .filter(({ item }) => Boolean(String(item.evidence_run_id ?? item.run_id ?? '').trim()))
      .map(({ item, kind }) => `${kind}:${item.group_id ?? item.ref}`),
  )]
  const selectedRunCount = new Set(
    displayed
      .filter(({ item, kind }) => selectedExportKeys.includes(`${kind}:${item.group_id ?? item.ref}`))
      .map(({ item }) => String(item.evidence_run_id ?? item.run_id ?? '').trim())
      .filter(Boolean),
  ).size
  const allExportSelected = exportableKeys.length > 0 && exportableKeys.every((k) => selectedExportKeys.includes(k))
  return (
    <Panel
      title="发现"
      subtitle="北京时间 04:00 刷新周期"
      actions={
        <Button
          size="sm"
          variant={exportMode ? 'secondary' : 'outline'}
          className="h-8 gap-1.5 px-2.5 text-xs"
          disabled={!exportableKeys.length || Boolean(exportingProgress)}
          title="勾选一条或多条发现记录，批量导出对应任务的识别证据包"
          onClick={() => {
            setExportMode((v) => {
              const next = !v
              if (next && !selectedExportKeys.length) {
                setSelectedExportKeys(exportableKeys)
              } else if (!next) {
                setSelectedExportKeys([])
              }
              return next
            })
          }}
        >
          <Download className="size-3.5" />
          {exportMode ? '退出导出' : '导出证据'}
        </Button>
      }
    >
      {exportMode && (
        <div className="mb-3 flex flex-wrap items-center gap-2 rounded-xl border border-primary/35 bg-primary/[0.06] px-3 py-2 text-xs">
          <label className="flex cursor-pointer items-center gap-1.5 font-medium text-foreground">
            <Checkbox
              checked={allExportSelected}
              onCheckedChange={(checked) => setSelectedExportKeys(checked === true ? exportableKeys : [])}
              aria-label="全选导出证据"
            />
            全选
          </label>
          <span className="text-[11px] text-muted-foreground tabular-nums">
            已选 {selectedExportKeys.length} 条 · {selectedRunCount} 轮任务
          </span>
          <div className="ml-auto flex items-center gap-1.5">
            <Button
              size="sm"
              variant="ghost"
              className="h-7 px-2 text-[11px]"
              disabled={Boolean(exportingProgress)}
              onClick={() => {
                setExportMode(false)
                setSelectedExportKeys([])
              }}
            >
              取消
            </Button>
            <Button
              size="sm"
              variant="default"
              className="h-7 gap-1 px-2.5 text-[11px]"
              disabled={!selectedRunCount || Boolean(exportingProgress)}
              onClick={() => void handleBatchExport(displayed)}
            >
              <Download className="size-3" />
              {exportingProgress ? `导出中 ${exportingProgress}…` : `导出 (${selectedRunCount})`}
            </Button>
          </div>
        </div>
      )}

      {/* 顶部概览计数 */}
      <div className="grid grid-cols-3 gap-2" title="按已定位的特殊奇波与奇波蛋组计数">
        {[
          [
            '特殊奇波',
            entries.filter((e) => e.kind === 'sightings' && isFresh(e.item, refreshCycle) && located(e.item)).length,
            'text-primary',
          ],
          ['奇波蛋', eggs.data?.located_count ?? 0, 'text-warning'],
          ['扫描记录', viewer.data?.runs.length ?? 0, 'text-foreground'],
        ].map(([label, value, tone]) => (
          <div key={String(label)} className="rounded-xl border border-border/60 bg-muted/25 px-3 py-2">
            <div className={cn('font-mono text-lg font-semibold tabular-nums', String(tone))}>{value}</div>
            <div className="text-[11px] text-muted-foreground">{label}</div>
          </div>
        ))}
      </div>

      {(health.data?.readonly || busy || error || message) && (
        <div className="mt-2.5 space-y-1.5 text-xs">
          {health.data?.readonly && <p className="rounded-lg border border-warning/30 bg-warning/10 px-2.5 py-1.5 text-warning">只读模式 · 列表不可修改</p>}
          {busy && <p className="rounded-lg border border-border/60 bg-muted/40 px-2.5 py-1.5 text-muted-foreground">请停止任务并连接后再管理列表。</p>}
          {error && <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-destructive">{error.message}</p>}
          {message && <p role="status" className="rounded-lg border border-primary/25 bg-primary/5 px-2.5 py-1.5 text-primary">{message}</p>}
        </div>
      )}
      {/* 统一发现列表（去重合并原"已定位"与"发现档案"双列表） */}
      <div className="mt-3 flex items-center justify-between gap-2">
        <div className="flex flex-1 items-center gap-1 rounded-xl bg-muted/60 p-1 text-xs" role="group" aria-label="按类别筛选发现">
          {([
            ['all', `全部 ${displayed.length}`],
            ['sightings', `特殊奇波 ${sightingsCount}`],
            ['eggs', `奇波蛋 ${eggsCount}`],
            ...(suspectedRecords.length ? [['suspected', `疑似 ${suspectedRecords.length}`] as const] : []),
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setKindFilter(key)}
              className={cn(
                'flex-1 rounded-lg py-1 text-center text-[11px] font-medium transition-all outline-none focus-visible:ring-[3px] focus-visible:ring-ring',
                kindFilter === key ? 'bg-card text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
              )}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-2.5 flex flex-col gap-2">
        {sightings.isPending || eggs.isPending ? (
          <p className="py-6 text-center text-xs text-muted-foreground">加载发现…</p>
        ) : !activeCards.length ? (
          <div className="rounded-xl border border-dashed border-border/70 bg-muted/20 px-4 py-6 text-center">
            <p className="text-xs font-medium text-muted-foreground">暂无待处理的发现记录</p>
            <p className="mt-1 text-[11px] text-muted-foreground/80">完成巡航扫描后，识别到的特殊奇波与奇波蛋会显示在这里。</p>
          </div>
        ) : (
          activeCards.map(({ item, kind }) => {
            const key = `${kind}:${item.group_id ?? item.ref}`
            const isLoc = located(item)
            const pos = isLoc ? (item.position as [number, number]) : estimatedPoint(item)
            const possible = kind === 'sightings' && pos ? nearbyPossibleSpecies(pos, geometry.data?.spawns) : []
            const expiry = kind === 'sightings' ? specialKiboExpiry(item.last_seen) : null
            const runTag = String(item.evidence_run_id ?? item.run_id ?? '').trim()
            const isChecked = selectedExportKeys.includes(key)
            const isSelected = selected === key
            const isSus = !isLoc || Boolean(item.suspected)
            const focusPoint = () => {
              if (exportMode && runTag) {
                toggleExportKey(key)
                return
              }
              setSelected(isSelected ? null : key)
              if (pos) mapController.flyTo(pos[0], pos[1])
            }
            return (
              <div
                key={key}
                data-discovery-key={key}
                role="button"
                tabIndex={0}
                onClick={focusPoint}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    focusPoint()
                  }
                }}
                title={exportMode ? '勾选/取消勾选以批量导出' : '点击定位到地图并展开详情'}
                className={cn(
                  'flex cursor-pointer flex-col gap-2 rounded-xl border p-2.5 transition-all outline-none focus-visible:ring-[3px] focus-visible:ring-ring',
                  exportMode && isChecked
                    ? 'border-primary/60 bg-primary/[0.08] shadow-xs'
                    : isSelected
                      ? 'border-primary/50 bg-primary/[0.05] shadow-xs'
                      : 'border-border/60 bg-card/70 hover:border-primary/40 hover:bg-muted/35',
                )}
              >
                {/* 第一行：图标 + 可能奇波头像 + 完整坐标 + 状态徽标 */}
                <div className="flex items-center gap-2">
                  {exportMode && runTag && (
                    <span onClick={(e) => e.stopPropagation()} className="flex shrink-0 items-center">
                      <Checkbox
                        checked={isChecked}
                        onCheckedChange={() => toggleExportKey(key)}
                        aria-label={`选择导出任务 #${runTag.slice(0, 8)}`}
                      />
                    </span>
                  )}
                  <SpeciesPortrait
                    icon={kind === 'eggs' ? 'egg' : 'special'}
                    name={kind === 'eggs' ? '奇波蛋' : '特殊奇波'}
                    className={cn('size-6 shrink-0', isSus && 'opacity-70')}
                  />
                  {kind === 'sightings' && possible.length > 0 && (
                    <div className="flex shrink-0 items-center -space-x-1" title={`可能刷新：${possible.map((s) => s.name).join(' / ')}`}>
                      {possible.slice(0, 4).map((sp) => (
                        <SpeciesPortrait
                          key={`${sp.species_id}:${sp.portrait_key}`}
                          icon={sp.portrait_key}
                          name={sp.name}
                          className="size-5 rounded-full bg-muted/80 ring-1 ring-border"
                        />
                      ))}
                    </div>
                  )}
                  <span className="min-w-0 flex-1 font-mono text-xs font-medium text-foreground tabular-nums">
                    {pos ? `${isLoc ? '' : '~'}(${pos[0].toFixed(1)}, ${pos[1].toFixed(1)})` : '未定位'}
                  </span>
                  {pos && (
                    <button
                      type="button"
                      title="复制坐标"
                      aria-label="复制坐标"
                      onClick={(e) => {
                        e.stopPropagation()
                        void copy(`${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}`)
                      }}
                      className="inline-flex size-5 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                    >
                      <Copy className="size-3" />
                    </button>
                  )}
                  {isSus && (
                    <span className="inline-flex shrink-0 items-center gap-0.5 rounded-full bg-warning/15 px-1.5 py-0.5 text-[10px] font-medium text-warning">
                      <ShieldQuestion className="size-3" />
                      疑似
                    </span>
                  )}
                  {expiry && !isSus && (
                    <span
                      className={cn(
                        'shrink-0 rounded-full px-2 py-0.5 text-[10px] font-medium tabular-nums',
                        expiry.expired
                          ? 'bg-destructive/15 text-destructive'
                          : 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400',
                      )}
                    >
                      {expiry.label}
                    </span>
                  )}
                  {kind === 'eggs' && item.vanished && (
                    <span className="shrink-0 rounded-full bg-destructive/15 px-2 py-0.5 text-[10px] font-medium text-destructive">
                      已消失
                    </span>
                  )}
                </div>

                {/* 第二行：截图证据 + 任务编号 + 观测/时间 + 误报/已捕获 */}
                <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
                  {item.evidence_image?.status === 'available' && runTag && (
                    <Button
                      size="sm"
                      variant={previewKey === key ? 'secondary' : 'ghost'}
                      className="h-6 px-2 text-[11px] text-muted-foreground hover:text-foreground"
                      onMouseEnter={() => setHoverPreviewKey(key)}
                      onMouseLeave={() => setHoverPreviewKey((prev) => (prev === key ? null : prev))}
                      onClick={() => setPreviewKey((prev) => (prev === key ? null : key))}
                    >
                      {previewKey === key ? '收起截图' : '截图证据'}
                    </Button>
                  )}
                  {runTag && (
                    <span
                      title={`任务编号：${runTag} · ${item.observations} 次观测`}
                      className="mr-auto rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground tabular-nums"
                    >
                      #{runTag.slice(0, 8)} · {item.observations}次{stamp(item.last_seen) ? ` · ${stamp(item.last_seen)}` : ''}
                    </span>
                  )}
                  {!runTag && (
                    <span className="mr-auto text-[10px] text-muted-foreground tabular-nums">
                      {item.observations}次观测{stamp(item.last_seen) ? ` · ${stamp(item.last_seen)}` : ''}
                    </span>
                  )}
                  {Boolean(item.suspected_review) ? (
                    <Button
                      size="sm"
                      variant="outline"
                      className="h-6 border-destructive/40 px-2 text-[11px] text-destructive hover:bg-destructive/10"
                      disabled={locked}
                      onClick={() => void apply('sightings', [item.ref], 'dismiss', true)}
                    >
                      删除
                    </Button>
                  ) : (
                    <>
                      <Button
                        size="sm"
                        variant="outline"
                        className="h-6 px-2 text-[11px]"
                        disabled={reviewLocked}
                        onClick={() => void handleReview(key, 'false_positive')}
                      >
                        误报
                      </Button>
                      <Button
                        size="sm"
                        variant="default"
                        className="h-6 px-2 text-[11px]"
                        disabled={reviewLocked}
                        onClick={() => void handleReview(key, 'captured')}
                      >
                        已捕获
                      </Button>
                    </>
                  )}
                </div>

                {/* 展开截图证据 */}
                {(previewKey === key || hoverPreviewKey === key)
                  && item.evidence_image?.status === 'available'
                  && runTag && (
                  <div className="pt-1" onClick={(e) => e.stopPropagation()}>
                    <EvidenceImage
                      mid={mid}
                      runId={runTag}
                      kind={item.evidence_image_kind ?? (kind === 'eggs' ? 'egg' : 'special')}
                      image={item.evidence_image}
                      overlay={extractOverlayFromRecord(item, kind)}
                      compact
                    />
                  </div>
                )}

                {/* 点击卡片展开内联详情 */}
                {isSelected && active && (
                  <div className="mt-1 border-t border-border/50 pt-2" onClick={(e) => e.stopPropagation()}>
                    <DiscoveryEvidence
                      key={`${mid}:${selected}`}
                      target={active}
                      records={evidenceRecords(active.kind === 'eggs' ? eggs.data : sightings.data, active.kind, mid)}
                      runs={[...(viewer.data?.runs ?? []), ...(viewer.data?.archived_runs ?? [])]}
                      onCopy={copy}
                      onHide={() => void act()}
                      pending={locked}
                      onVisit={onVisit}
                    />
                  </div>
                )}
              </div>
            )
          })
        )}
      </div>

      {/* 已归档记录（默认折叠） */}
      {archivedCards.length > 0 && (
        <details className="mt-3 rounded-xl border border-border/60 bg-muted/15 px-3 py-2 text-xs">
          <summary className="cursor-pointer select-none font-medium text-muted-foreground hover:text-foreground">
            已归档记录（{archivedCards.length}）
          </summary>
          <div className="mt-2 flex flex-col gap-1.5">
            {archivedCards.map(({ item, kind }) => {
              const key = `${kind}:${item.group_id ?? item.ref}`
              const rev = reviews[key]
              const isCaptured = rev?.status === 'captured'
              const pos = located(item) ? (item.position as [number, number]) : estimatedPoint(item)
              return (
                <div
                  key={key}
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    setSelected(key)
                    if (pos) mapController.flyTo(pos[0], pos[1])
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      setSelected(key)
                      if (pos) mapController.flyTo(pos[0], pos[1])
                    }
                  }}
                  className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-border/50 bg-background/70 px-2 py-1.5 transition-colors hover:bg-muted/45"
                >
                  <SpeciesPortrait
                    icon={kind === 'eggs' ? 'egg' : 'special'}
                    name={kind === 'eggs' ? '奇波蛋' : '特殊奇波'}
                    className="size-5 shrink-0"
                  />
                  <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-muted-foreground tabular-nums">
                    {pos ? `(${pos[0].toFixed(1)}, ${pos[1].toFixed(1)})` : '未定位'}
                  </span>
                  <span
                    className={cn(
                      'shrink-0 rounded-full px-2 py-0.5 text-[10px] font-medium',
                      isCaptured
                        ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                        : 'bg-warning/15 text-warning',
                    )}
                  >
                    {isCaptured ? '已捕获' : '误报'}
                  </span>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-6 px-1.5 text-[11px] text-muted-foreground"
                    disabled={reviewLocked}
                    onClick={(e) => {
                      e.stopPropagation()
                      void handleReview(key, 'active')
                    }}
                  >
                    恢复
                  </Button>
                </div>
              )
            })}
          </div>
        </details>
      )}

      {/* 次级管理与目录工具（统一折叠收纳，保持主界面清爽） */}
      <details className="mt-3 rounded-xl border border-border/60 bg-muted/15 px-3 py-2 text-xs text-muted-foreground">
        <summary className="cursor-pointer select-none font-medium text-foreground/80 hover:text-foreground">
          列表管理与固定目录{excluded.length > 0 ? ` · 已排除 ${excluded.length}` : ''}
        </summary>
        <div className="mt-2.5 space-y-3 border-t border-border/50 pt-2.5">
          <div className="space-y-1.5 rounded-lg border border-border/60 bg-background/60 p-2.5">
            {(['sightings', 'eggs'] as const).map((kind) => {
              const data = kind === 'sightings' ? sightings.data : eggs.data
              const refs = (data?.groups ?? []).flatMap((item) => item.members?.map((member) => member.ref) ?? [item.ref])
              const hidden = data?.dismissed ?? []
              return (
                <div key={kind} className="flex items-center gap-1.5 border-t border-border/40 pt-1.5 first:border-t-0 first:pt-0">
                  <span className="min-w-0 flex-1 font-medium text-foreground">
                    {kind === 'eggs' ? '奇波蛋' : '特殊奇波'}
                    {hidden.length > 0 && <span className="ml-1.5 font-normal text-[11px] text-muted-foreground">已隐藏 {hidden.length}</span>}
                  </span>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-6 px-2 text-[11px]"
                    disabled={locked || !refs.length || data === undefined}
                    onClick={() => void apply(kind, refs, 'dismiss')}
                  >
                    清空
                  </Button>
                  {hidden.length > 0 && (
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-6 px-2 text-[11px]"
                      disabled={locked}
                      onClick={() =>
                        void apply(
                          kind,
                          hidden.map((item) => item.ref),
                          'restore',
                        )
                      }
                    >
                      恢复
                    </Button>
                  )}
                </div>
              )
            })}
          </div>

          <FixedEggCatalogSection
            key={`catalog:${mid}`}
            mid={mid}
            catalog={eggs.data?.fixed_catalog}
            loading={eggs.isPending}
            failed={Boolean(eggs.error)}
          />

          {experimentalUnlocked && (
            <TrialDiscoverySection
              key={mid}
              mid={mid}
              runs={[...(viewer.data?.runs ?? []), ...(viewer.data?.archived_runs ?? [])]}
              onVisit={onVisit}
            />
          )}

          {excluded.length > 0 && (
            <div className="divide-y rounded-lg border border-border/60 bg-background/60 px-2.5" role="list" aria-label="分类排除记录">
              {excluded.map(({ item, kind }) => (
                <div key={`${kind}:${item.ref}`} role="listitem" className="flex items-center justify-between gap-2 py-1.5">
                  <p className="min-w-0 flex-1 truncate">
                    {kind === 'eggs' ? '奇波蛋' : '特殊奇波'} · {String(item.id ?? '未编号')} ·{' '}
                    {item.boss_site ? `Boss 点位 ${item.boss_site.name ?? ''}` : classificationLabel(item.classification)}
                  </p>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-6 shrink-0 px-2 text-[11px]"
                    onClick={() => setSelected(discoveryKey(kind, item, true))}
                  >
                    查看
                  </Button>
                </div>
              ))}
            </div>
          )}
        </div>
      </details>

      {/* 当选中了已排除记录时展示其详情 */}
      {active?.excluded && (
        <div className="mt-3 rounded-xl border border-border/60 bg-card/70 p-3">
          <div className="mb-2 text-xs font-semibold text-foreground">分类排除详情</div>
          <DiscoveryEvidence
            key={`${mid}:${selected}`}
            target={active}
            records={evidenceRecords(active.kind === 'eggs' ? eggs.data : sightings.data, active.kind, mid)}
            runs={[...(viewer.data?.runs ?? []), ...(viewer.data?.archived_runs ?? [])]}
            onCopy={copy}
            onHide={() => void act()}
            pending={locked}
            onVisit={onVisit}
          />
        </div>
      )}
    </Panel>
  )
}
