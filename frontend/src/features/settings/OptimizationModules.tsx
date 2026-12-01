import { useRef, useState } from 'react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'
import { useConfigPending, useConfigReset, useConfigSet, useMapPending } from '@/lib/queries'
import { PATROL_SCHEME_AA, PATROL_SCHEME_KEY, PERCEPTION_MODE_KEY } from '@/lib/patrol-state'
import type { ConfigItem, OptimizationCatalog, OptimizationModule, OptimizationVariant } from '@/lib/types'

const statusLabels: Record<string, string> = {
  baseline: '基线',
  candidate: '候选',
  negative: '负收益',
  unsupported: '暂不支持',
}
const unavailable = (variant: OptimizationVariant) =>
  variant.available === false || variant.runtime_available === false
const negative = (variant: OptimizationVariant) =>
  variant.status === 'negative' || variant.expected_score < 0 ||
  (variant.measured_score != null && variant.measured_score < 0)
const score = (value: number | null | undefined) => value == null ? '未测' : value > 0 ? `+${value}` : String(value)

function OptimizationModuleCard({
  module,
  item,
  locked,
  existingRecognition,
}: {
  module: OptimizationModule
  item?: ConfigItem
  locked: boolean
  existingRecognition: boolean
}) {
  const save = useConfigSet()
  const reset = useConfigReset()
  const pending = useConfigPending()
  const mapPending = useMapPending()
  const inFlight = useRef(false)
  const [writeError, setWriteError] = useState('')
  const [sessionOnly, setSessionOnly] = useState(false)
  // 目录没有选择权；包括未知/不可用的已保存值在内，全部以完整 ConfigItem 为准。
  const value = typeof item?.value === 'string' ? item.value : undefined
  const selected = module.variants.find((variant) => variant.value === value)
  const defaultVariant = module.variants.find((variant) => variant.value === item?.default)
  const changed = Boolean(item && item.value !== item.default)
  const disabled = locked || pending || mapPending || save.isPending || reset.isPending || !item
  const canSelect = (variant: OptimizationVariant) => !unavailable(variant) && item?.options.includes(variant.value)
  const resetDisabled = disabled || !changed || !defaultVariant || !canSelect(defaultVariant)
  const write = async (kind: 'set' | 'reset', next?: string) => {
    if (disabled || inFlight.current || !item) return
    if (kind === 'reset') {
      if (resetDisabled) return
    } else {
      const variant = module.variants.find((entry) => entry.value === next)
      if (next === value || !variant || !canSelect(variant)) return
    }
    inFlight.current = true
    setWriteError('')
    setSessionOnly(false)
    try {
      const result = kind === 'reset'
        ? await reset.mutateAsync(item.key)
        : await save.mutateAsync({ key: item.key, value: next })
      setSessionOnly(result.readonly === true)
    } catch (error) {
      setWriteError(`${kind === 'reset' ? '恢复默认' : '选择保存'}失败：${error instanceof Error ? error.message : '请重试'}`)
    } finally {
      inFlight.current = false
    }
  }
  const selectedProblem = !item ? '当前配置尚未提供该模块，无法修改。'
    : !selected ? `已保存的选择「${value ?? '未知'}」在当前版本中不存在，请重新选择。`
    : !canSelect(selected) ? selected.unavailable_reason || '当前变体尚未支持或缺少本地资源。'
    : ''
  const blockedVariants = module.variants.filter((variant) => unavailable(variant))

  return (
    <article data-config-key={module.key} aria-label={module.label} className="rounded-xl border bg-card p-4">
      <header className="flex flex-wrap items-center gap-2">
        <h3 className="min-w-0 flex-1 text-sm font-semibold">{module.label}</h3>
        {changed && <span className="text-xs text-muted-foreground">已修改</span>}
        <Badge>{module.mode === 'live' ? '实时模块 · live' : '仅影子 · shadow'}</Badge>
      </header>
      <fieldset disabled={disabled} className="mt-3 flex items-center gap-2">
        <Select
          aria-label={`${module.label}当前变体`}
          className="min-w-0 flex-1"
          value={value || undefined}
          placeholder="当前变体未提供"
          disabled={disabled}
          options={[
            ...(value && !selected ? [{ value, label: `已保存的未知变体：${value}`, disabled: true }] : []),
            ...module.variants.map((variant) => ({
              value: variant.value,
              label: `${variant.label}${negative(variant) ? ' · 负收益' : ''}${canSelect(variant) ? '' : ' · 不可用'}`,
              disabled: !canSelect(variant),
            })),
          ]}
          onValueChange={(next) => void write('set', next)}
        />
        <Button
          size="sm"
          variant="ghost"
          aria-label={`${module.label}恢复默认`}
          disabled={resetDisabled}
          onClick={() => void write('reset')}
        >恢复默认</Button>
      </fieldset>
      {selectedProblem && <p role="alert" className="mt-2 text-xs leading-relaxed text-warning">{selectedProblem} 当前选择会保留；不可用的选择不能用于新一轮巡航。</p>}
      {module.id === 'intake' && existingRecognition && (
        <p className="mt-2 text-xs leading-relaxed text-muted-foreground">当前使用现有识别，此模块不适用。</p>
      )}
      {module.id === 'icon_tracking' && (
        <p className="mt-2 text-xs leading-relaxed text-muted-foreground">蛋和特殊奇波共用同一套连续识别，默认按多目标跟踪。仅 AA 生效。</p>
      )}
      {module.id === 'site_binding' && (
        <p className="mt-2 text-xs leading-relaxed text-muted-foreground">目录标记是按刷新点关联推测的位置，不是实测坐标。默认把同一蛋巢的短轨迹合并成一个标记；不同巢穴和特殊奇波不会合并。仅 AA 生效。</p>
      )}
      {!existingRecognition && (module.id === 'icon_tracking' || module.id === 'site_binding') && (
        <p className="mt-2 text-xs leading-relaxed text-muted-foreground">蛋模型试用与规则按同一原帧融合，不重复计票；同帧对照不改正式发现。模型失败会明确标记降级，规则仍可运行。</p>
      )}
      {selected && (
        <>
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
            <span className="break-all font-mono text-muted-foreground">版本 {selected.version}</span>
            <Badge tone={negative(selected) || unavailable(selected) ? 'warning' : 'neutral'}>
              {statusLabels[selected.status] ?? selected.status}
            </Badge>
          </div>
          <div className="mt-3 space-y-1 text-xs leading-relaxed">
            <p>预期收益 <span className="font-mono font-medium tabular-nums">{score(selected.expected_score)}</span></p>
            <p>
              已测收益 <span className="font-mono font-medium tabular-nums">{score(selected.measured_score)}</span>
              <span className="text-muted-foreground"> · 范围：{selected.measurement_scope || '未提供测量范围'}</span>
            </p>
          </div>
          {negative(selected) && (
            <p role="status" className="mt-2 text-xs leading-relaxed text-warning">
              此变体实测为负收益，不建议启用。{module.mode === 'shadow' ? '影子模块仍可显式选择作对照。' : '可切回旧模式。'}
            </p>
          )}
        </>
      )}
      <dl className="mt-3 space-y-2 text-xs leading-relaxed">
        <div><dt className="font-medium">优化理由</dt><dd className="mt-0.5 text-muted-foreground">{module.reason}</dd></div>
        {selected && (
          <>
            <div><dt className="font-medium">收益</dt><dd className="mt-0.5 text-muted-foreground">{selected.benefit || '未提供'}</dd></div>
            <div><dt className="font-medium">代价</dt><dd className="mt-0.5 text-muted-foreground">{selected.cost || '未提供'}</dd></div>
            <div><dt className="font-medium">证据</dt><dd className="mt-0.5 break-words text-muted-foreground">{selected.evidence || '未提供'}</dd></div>
          </>
        )}
      </dl>
      {blockedVariants.map((variant) => (
        <p key={variant.value} className="mt-2 text-xs leading-relaxed text-muted-foreground">
          {variant.label}不可用：{variant.unavailable_reason || '尚未支持或本地资源不可用'}
        </p>
      ))}
      {module.history.length > 0 && (
        <details className="mt-3 border-t border-border/60 pt-2">
          <summary className="cursor-pointer rounded-lg py-1 text-xs font-medium outline-none marker:text-muted-foreground focus-visible:ring-[3px] focus-visible:ring-ring">
            版本历史（{module.history.length}）
          </summary>
          <ul className="mt-2 space-y-2 text-xs leading-relaxed text-muted-foreground">
            {module.history.map((entry, index) => (
              <li key={`${entry.version}-${index}`}><span className="break-all font-mono">{entry.version}</span> · {entry.outcome}</li>
            ))}
          </ul>
        </details>
      )}
      {sessionOnly && <p role="status" className="mt-2 text-xs text-muted-foreground">只读模式：修改仅对当前会话生效，未写盘。</p>}
      {writeError && <p role="alert" className="mt-2 text-xs text-destructive">{writeError}</p>}
    </article>
  )
}

export function OptimizationModules({
  catalog,
  items,
  locked,
}: {
  catalog?: OptimizationCatalog
  items: ConfigItem[]
  locked: boolean
}) {
  if (!catalog?.modules.length) return null
  const aaSelected = items.find((item) => item.key === PATROL_SCHEME_KEY)?.value === PATROL_SCHEME_AA
  const perception = items.find((item) => item.key === PERCEPTION_MODE_KEY)
  return (
    <section aria-labelledby="optimization-modules-title" className="mt-5 space-y-3">
      <div>
        <h3 id="optimization-modules-title" className="text-sm font-semibold">AA 优化模块</h3>
        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
          以下模块仅 AA 生效；{aaSelected ? '当前已选 AA。' : '当前未选 AA，仅保存选择不生效。'}
          影子模块只记录对照数据，不改变巡航行为。
        </p>
        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
          共 {catalog.modules.filter((module) => module.mode === 'live').length} 项生效模块、{catalog.modules.filter((module) => module.mode === 'shadow').length} 项影子模块。停止巡航后修改，下次运行生效。
        </p>
        <p className="mt-2 text-xs font-medium">收益评分 -2..+2，已测分数附测量范围</p>
        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
          分数是手工估计，不是自动评分；未测的显示"未测"。
          {catalog.score_scale.description}
        </p>
        <p className="mt-1 break-all font-mono text-xs text-muted-foreground">目录 {catalog.version}</p>
      </div>
      <div className="space-y-3">
        {catalog.modules.map((module) => (
          <OptimizationModuleCard
            key={module.id}
            module={module}
            item={items.find((item) => item.key === module.key)}
            locked={locked}
            existingRecognition={!perception || perception.value === 'existing'}
          />
        ))}
      </div>
    </section>
  )
}
