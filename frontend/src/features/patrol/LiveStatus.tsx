import { useEffect, useState } from 'react'
import { Badge } from '@/components/ui/badge'
import { Section } from '@/components/shell/Panel'
import { formatElapsed } from '@/lib/utils'
import { useEngine } from '@/stores/engine'
import { useHealth } from '@/lib/queries'
import { discoveryCount, progressPercent } from '@/lib/live-state'
import { displayRuntimeInfo, runtimePresentation } from '@/lib/patrol-state'

/** 遥测字段：key 是引擎 task.info 的字段名；坐标跨两列避免被截断。 */
const TELEMETRY: { key: string; label: string; span?: number }[] = [
  { key: '当前航点', label: '当前航点' },
  { key: '面板速度', label: '面板速度' },
  { key: '饱食度档位', label: '饱食度' },
  { key: '发现计数', label: '发现奇波' },
  { key: '配准状态', label: '配准' },
  { key: '当前朝向', label: '朝向' },
  { key: '当前坐标', label: '坐标', span: 2 },
  { key: '饱食度速度倍率', label: '速度倍率' },
]

/** 「其他」列表隐藏的冗余或内部调试字段（前缀匹配）。 */
const HIDDEN_EXTRA_KEYS = new Set([
  '速度来源',
  'Special icon sightings',
  '饱食度',
  '饱食度速度倍率',
])

/** 清洗冗长的括号说明（如「18/22（半径12m）」->「18/22」、「851（面板值）」->「851」）。 */
function cleanTelemetryValue(key: string, value: unknown): string {
  if (value == null || value === '') return '—'
  const text = String(value).trim()
  if (key === '当前航点' || key === '面板速度') {
    return text.replace(/\s*[（(][^）)]*[）)]\s*$/u, '').trim() || text
  }
  return text
}

/** 饱食度三档 -> 指示灯色调。绿=满速，黄=80%，红=50%。 */
const SATIETY_TONE: Record<string, string> = {
  green: 'text-emerald-400',
  yellow: 'text-amber-400',
  red: 'text-rose-400',
  unknown: 'text-muted-foreground',
}
const SATIETY_LABEL: Record<string, string> = {
  green: '● 充足',
  yellow: '● 偏低',
  red: '● 危险',
  unknown: '○ 待采集',
}
const fmt = (v: unknown) => (v == null || v === '' ? '—' : String(v))

/** 运行中的实时状态，只在任务启用时出现在面板顶部。 */
export function LiveStatus() {
  const { snapshot, receivedAt } = useEngine()
  const simulate = useHealth().data?.simulate
  const mode = runtimePresentation(simulate)
  const demo = mode.kind !== 'real'
  const [, tick] = useState(0)
  useEffect(() => {
    if (!snapshot.running) return
    const id = window.setInterval(() => tick((n) => n + 1), 1000)
    return () => window.clearInterval(id)
  }, [snapshot.running])

  const info = displayRuntimeInfo(snapshot.info, simulate)
  const elapsed = snapshot.elapsed + (snapshot.running ? (performance.now() - receivedAt) / 1000 : 0)
  const progress = String(info['扫描进度'] ?? '')
  const pct = progressPercent(progress)
  const known = new Set([...TELEMETRY.map((t) => t.key), '扫描进度'])
  // 只突出显示后端正在发布的倒计时，不以发起 POST 的时间推算。
  const recoveryCountdown = snapshot.running ? Object.entries(info).find(([key, value]) =>
    key.replace(/\([^)]*\)$/, '') === 'WASD' && typeof value === 'string' && value.startsWith('失败后继续：')) : undefined
  const handoff = !demo && typeof info['跟飞前台交接'] === 'string' ? info['跟飞前台交接'] : null
  const extra = Object.entries(info).filter(([k, v]) => {
    const baseKey = k.replace(/\([^)]*\)$/, '')
    if (known.has(k) || known.has(baseKey) || HIDDEN_EXTRA_KEYS.has(baseKey)) return false
    if (k === recoveryCountdown?.[0] || k === '跟飞前台交接') return false
    if (baseKey === '截图回退原因' && (v == null || v === '' || v === '无')) return false
    return true
  })

  // 多路线剩余进度与预计剩余时间（放运行时间旁边的小字）。
  // 数据源：后端 info 的「航线进度 x/n」（含正在飞的第 x 条）+ 已运行时长。
  // 注意 key 可能带多账号后缀「航线进度(abcd)」，用前缀匹配而不是精确 key。
  const routeEntry = Object.entries(info).find(([k]) => k.replace(/\([^)]*\)$/, '') === '航线进度')
  const routeProgress = /^(\d+)\s*\/\s*(\d+)$/.exec(String(routeEntry?.[1] ?? ''))
  const routeIndex = routeProgress ? Number(routeProgress[1]) : null // 正在飞第几条（1 基）
  const routeTotal = routeProgress ? Number(routeProgress[2]) : null
  const remainingRoutes =
    routeIndex !== null && routeTotal !== null
      ? Math.max(0, routeTotal - routeIndex) // 含当前这条还剩的：x=2/3 → 剩 1 条
      : null
  // 预计剩余时间：已用时 / 已完成航线数 × 剩余航线数。
  // 完成数 = routeIndex - 1；第 1 条进行中（<1）无法按航线外推 → 用扫描
  // 进度百分比外推：已用时/(已飞%) × 剩余%。
  let etaText: string | null = null
  if (routeIndex !== null && routeTotal !== null && snapshot.running && routeTotal - routeIndex > 0) {
    const remainingRoutes = routeTotal - routeIndex
    const doneRoutes = routeIndex - 1
    const pctNum = pct
    if (doneRoutes >= 1) {
      etaText = `预计剩余 ${Math.max(1, Math.round(((elapsed / doneRoutes) * remainingRoutes) / 60))} 分钟`
    } else if (pctNum !== null && pctNum > 3) {
      const remainMin = ((elapsed / pctNum) * (100 - pctNum)) / 60
      etaText = `本航线约剩 ${Math.max(1, Math.round(remainMin))} 分钟`
    } else {
      etaText = '估算中…'
    }
  }

  return (
    <div data-runtime-status className="rounded-xl border bg-gradient-to-b from-accent/60 to-card p-4">
      <div className="flex items-center justify-between">
        <Badge tone={snapshot.running ? 'success' : 'warning'} dot={snapshot.running && !demo ? 'pulse' : true}>
          {mode.kind === 'demo' ? (snapshot.paused ? '演示已暂停' : '演示运行中') : snapshot.phase}
        </Badge>
        <span className="font-mono text-2xl font-medium tracking-tight tabular-nums">{formatElapsed(elapsed)}</span>
      </div>
      {handoff && <p role="status" className="mt-2 rounded-lg border border-warning/25 bg-warning/[0.06] px-3 py-2 text-xs font-medium">{handoff}</p>}
      {recoveryCountdown && (
        <p role="status" className="mt-2 rounded-lg border border-warning/25 bg-warning/[0.06] px-3 py-2 text-xs leading-relaxed font-medium">
          {recoveryCountdown[1]}
        </p>
      )}
      {(remainingRoutes !== null || etaText) && (
        <div className="-mt-1 text-right text-xs text-muted-foreground" data-route-remaining>
          {routeIndex !== null && routeTotal !== null && (
            <span>
              航线 {routeIndex}/{routeTotal}
            </span>
          )}
          {remainingRoutes !== null && routeTotal !== null && routeTotal > 1 && <span className="mx-1.5">·</span>}
          {remainingRoutes !== null && routeTotal !== null && routeTotal > 1 && <span>剩余 {remainingRoutes} 条</span>}
          {etaText && <span className="mx-1.5">·</span>}
          {etaText && <span className="tabular-nums">{etaText}</span>}
        </div>
      )}
      {progress && (
        <div className="mt-3">
          <div
            role="progressbar"
            aria-label="扫描进度"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={pct ?? undefined}
            aria-valuetext={progress}
            className="h-1.5 overflow-hidden rounded-full bg-foreground/10"
          >
            <div
              className="h-full rounded-full bg-primary transition-[width] duration-500"
              style={{ width: `${pct ?? 0}%` }}
            />
          </div>
          <div className="mt-1.5 text-xs text-muted-foreground">{progress}</div>
        </div>
      )}
      {!demo && (
        <div className="mt-4 grid grid-cols-3 gap-x-3 gap-y-3">
          {TELEMETRY.map((t) => {
            const raw = info[t.key]
            const isSatiety = t.key === '饱食度档位'
            const level = isSatiety ? String(raw ?? 'unknown') : ''
            return (
              <div key={t.key} className={t.span === 2 ? 'col-span-2 min-w-0' : 'min-w-0'}>
                <div className="text-[11px] text-muted-foreground">{t.label}</div>
                <div
                  className={
                    'mt-0.5 font-mono text-sm tabular-nums ' +
                    (t.span === 2 ? 'break-all ' : 'truncate ') +
                    (isSatiety ? (SATIETY_TONE[level] ?? SATIETY_TONE.unknown) : '')
                  }
                  title={isSatiety ? String(info['饱食度'] ?? '') : cleanTelemetryValue(t.key, raw)}
                >
                  {isSatiety
                    ? (SATIETY_LABEL[level] ?? SATIETY_LABEL.unknown)
                    : cleanTelemetryValue(t.key, t.key === '发现计数' ? discoveryCount(info) : raw)}
                </div>
              </div>
            )
          })}
        </div>
      )}
      {extra.length > 0 && (
        <Section title="其他" className="mt-4">
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
            {extra.map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="text-muted-foreground">{k}</dt>
                <dd className="truncate text-right font-mono tabular-nums">{fmt(v)}</dd>
              </div>
            ))}
          </dl>
        </Section>
      )}
    </div>
  )
}
