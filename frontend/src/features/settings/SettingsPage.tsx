import { AboutPage } from './AboutPage'
import { SpecialKiboAlarmSettings } from './SpecialKiboAlarmSettings'
import { ResourceSetupPanel } from '@/features/setup/ResourceSetupPanel'
import { OptimizationModules } from './OptimizationModules'
import { TriangleAlert } from 'lucide-react'
import { useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'
import { Segmented } from '@/components/ui/segmented'
import { Switch } from '@/components/ui/switch'
import { Badge } from '@/components/ui/badge'
import { ConfigRow } from '@/features/config/ConfigField'
import { useConfigPending, useConfigSchema, useConfigSet, useHealth, useMapPending, usePerceptionModels } from '@/lib/queries'
import { cn } from '@/lib/utils'
import { useUi } from '@/stores/ui'
import { useEngine } from '@/stores/engine'
import {
  isTaskActive, perceptionControlOptions, PATROL_SCHEME_KEY,
  PERCEPTION_MODE_KEY, PERCEPTION_MODEL_KEY, PERCEPTION_EXISTING, PERCEPTION_SHADOW, PERCEPTION_EGG_TRIAL,
} from '@/lib/patrol-state'
import type { ConfigItem } from '@/lib/types'
import { applicabilityLabels, configApplicability, isAdvancedConfig, visibleConfigCategories } from '@/lib/config-visibility'

/* 只保存用户明确选择的识别方式；模型、导航与启动门控保持独立。 */
function PerceptionModeControl({ item, scheme, locked }: { item: ConfigItem; scheme: unknown; locked: boolean }) {
  const health = useHealth()
  const save = useConfigSet()
  const configPending = useConfigPending()
  const mapPending = useMapPending()
  const inFlight = useRef(false)
  const [sessionOnly, setSessionOnly] = useState(false)
  const [saveError, setSaveError] = useState('')
  const disabled = locked || configPending || mapPending || save.isPending
  const options = perceptionControlOptions(item, scheme)
  const change = async (value: string) => {
    if (disabled || inFlight.current || value === item.value || !options.some((option) => option.value === value && !option.disabled)) return
    inFlight.current = true
    setSessionOnly(false)
    setSaveError('')
    try {
      const result = await save.mutateAsync({ key: PERCEPTION_MODE_KEY, value })
      setSessionOnly(health.data?.readonly === true || result.readonly === true)
    } catch (error) {
      setSaveError(`配置保存失败：${error instanceof Error ? error.message : '请重试'}`)
    } finally {
      inFlight.current = false
    }
  }
  return (
    <div data-config-key={item.key} className="space-y-2 border-b border-border/60 py-4">
      <h3 className="text-sm font-medium">发现识别方式 <span className="text-xs font-normal text-warning">实验性</span></h3>
      <Segmented
        aria-label="发现识别方式"
        value={String(item.value)}
        options={options.map((option) => ({ ...option, disabled: disabled || option.disabled }))}
        onValueChange={(value) => void change(value)}
      />
      {item.value === PERCEPTION_EXISTING && <p className="text-xs text-muted-foreground">标准识别无需选择模型。</p>}
      {item.value === PERCEPTION_SHADOW && <p className="text-xs text-warning">同帧对照仅记录差异，发现结果仍使用标准识别。</p>}
      {item.value === PERCEPTION_EGG_TRIAL && <p className="text-xs text-warning">蛋模型试用只增强蛋识别；推荐导航的连续识别按同一原帧融合规则，不重复计票。模型失败会明确降级到规则识别，仍须通过多帧与坐标检查；效果待验证。</p>}
      {sessionOnly && <p role="status" className="text-xs text-muted-foreground">只读模式：已确认的配置仅对当前会话生效，未写盘。</p>}
      {saveError && <p role="alert" className="text-xs text-destructive">{saveError}</p>}
    </div>
  )
}

/* 文件目录与策略的只读状态；加载页面不补写选择，也不执行推理预热。 */
function PerceptionModelControl({ item, locked }: { item: ConfigItem; locked: boolean }) {
  const models = usePerceptionModels(true)
  const save = useConfigSet()
  const pending = useConfigPending()
  const mapPending = useMapPending()
  const inFlight = useRef(false)
  const [sessionOnly, setSessionOnly] = useState(false)
  const [saveError, setSaveError] = useState('')
  const reference = typeof item.value === 'string' ? item.value : ''
  const rows = models.data?.models ?? []
  const selected = rows.find((row) => row.id === reference)
  const disabled = locked || pending || mapPending || save.isPending
  const change = async (value: string) => {
    if (disabled || inFlight.current || value === reference) return
    if (value && !rows.some((row) => row.id === value)) return
    inFlight.current = true
    setSaveError('')
    setSessionOnly(false)
    try {
      const result = await save.mutateAsync({ key: PERCEPTION_MODEL_KEY, value })
      setSessionOnly(result.readonly === true)
    } catch (error) {
      setSaveError(`模型选择保存失败：${error instanceof Error ? error.message : '请重试'}`)
    } finally {
      inFlight.current = false
    }
  }
  const status = models.error ? `模型状态读取失败：${models.error.message}`
    : models.isPending ? '正在读取本地模型文件…'
    : !reference ? '尚未选择模型（标准识别不需要模型）。'
    : !selected ? '已保存的模型不在当前目录中，请重新选择或清空。'
    : !selected.usable ? selected.reason || '模型文件未通过校验'
    : models.data?.selected.model_ref === reference && !models.data.selected.ready
      ? models.data.selected.reason || '当前模型选择未通过校验'
      : '目录元数据与文件校验已返回；推理初始化及识别效果尚未验证。'
  return (
    <div data-config-key={item.key} className="space-y-2 border-b border-border/60 py-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-medium">发现识别模型 <span className="text-xs font-normal text-warning">实验性</span></h3>
        <div className="flex items-center gap-2">
          <Button size="sm" variant="ghost" disabled={models.isFetching} onClick={() => void models.refetch()}>刷新状态</Button>
          <Button size="sm" variant="ghost" disabled={disabled || !reference} onClick={() => void change('')}>恢复默认</Button>
        </div>
      </div>
      <Select
        aria-label="发现识别模型"
        value={reference || undefined}
        placeholder="未选择本地模型"
        options={[
          ...(reference && !selected ? [{ value: reference, label: '已保存模型不可用' }] : []),
          ...rows.map((row) => ({ value: row.id, label: `${row.label}${row.version ? ` · ${row.version}` : ''}${row.usable ? '' : '（不可用）'}${row.development ? ' · 开发模型' : ''}` })),
        ]}
        disabled={disabled || models.isPending || Boolean(models.error) || !rows.length}
        onValueChange={(value) => void change(value)}
      />
      <p role={models.error ? 'alert' : 'status'} className="text-xs leading-relaxed text-muted-foreground">{status}</p>
      {selected && <p className="text-xs text-muted-foreground">{selected.backend} · {selected.device} · 策略 {selected.policy_version}</p>}
      {selected?.development && <p className="text-xs text-warning">开发模型：尚未完成校准，分数仅供参考。</p>}
      <p className="text-xs leading-relaxed text-muted-foreground">固定 OpenVINO CPU 后端与试验策略。上方选择“同帧对照”或“蛋模型试用”后才使用模型；恢复默认仅清空模型选择。</p>
      {sessionOnly && <p role="status" className="text-xs text-muted-foreground">只读模式：选择仅对当前会话生效，未写盘。</p>}
      {saveError && <p role="alert" className="text-xs text-destructive">{saveError}</p>}
    </div>
  )
}

/* 设置整页（DESIGN.md §5.5）：左侧分节导航，右侧按用途展开常用项与高级参数。
 * 关于/诊断不依赖任务 schema 或写锁；所有分类只投影展示，不改查询缓存。 */
export function SettingsPage() {
  const schema = useConfigSchema()
  const locked = useEngine((state) => isTaskActive(state.snapshot))
  const { settingsSection, setSettingsSection, experimentalUnlocked, showTerrain3D, setShowTerrain3D } = useUi()
  const cats = visibleConfigCategories(schema.data?.categories, schema.data?.experiments, experimentalUnlocked)
  const sections = [{ key: 'resources', title: '运行资源' }, ...cats.map((c) => ({ key: c.key, title: c.title })), { key: 'about', title: '关于与诊断' }]
  const about = settingsSection === 'about'
  const resources = settingsSection === 'resources'
  const activeSection = resources ? 'resources' : about ? 'about' : (cats.find((c) => c.key === settingsSection) ?? cats[0])?.key
  const current = cats.find((c) => c.key === settingsSection) ?? cats[0]
  const experimental = current?.key === 'experimental'
  const commonItems = current?.items.filter((item) => experimental || !isAdvancedConfig(item.key)) ?? []
  const advancedItems = current?.items.filter((item) => !experimental && isAdvancedConfig(item.key)) ?? []
  const rawItems = schema.data?.categories?.flatMap((category) => category.items) ?? []
  const perceptionMode = experimental ? rawItems.find((item) => item.key === PERCEPTION_MODE_KEY) : undefined
  const perceptionModel = experimental ? commonItems.find((item) => item.key === PERCEPTION_MODEL_KEY) : undefined
  const patrolScheme = rawItems.find((item) => item.key === PATROL_SCHEME_KEY)?.value

  return (
    <div className="flex h-full">
      <aside className="w-56 shrink-0 border-r px-3 py-6">
        <h1 className="mb-4 px-3 text-lg font-semibold tracking-tight">设置</h1>
        <nav aria-label="设置分类" className="flex flex-col gap-0.5">
          {sections.map((s) => (
            <button
              key={s.key}
              aria-current={activeSection === s.key ? 'page' : undefined}
              onClick={() => setSettingsSection(s.key)}
              className={cn(
                'flex h-9 items-center gap-2 rounded-xl px-3 text-left text-sm outline-none transition-colors focus-visible:ring-[3px] focus-visible:ring-ring',
                activeSection === s.key
                  ? 'bg-accent font-medium text-accent-foreground'
                  : 'text-muted-foreground hover:bg-muted hover:text-foreground',
              )}
            >
              {s.title}
            </button>
          ))}
          {!schema.data?.ready && (
            <p className="px-3 py-2 text-xs text-muted-foreground">
              {schema.error?.message ?? schema.data?.hint ?? '加载任务配置…'}
            </p>
          )}
        </nav>
      </aside>
      <main className="min-w-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl px-10 py-8">
          {resources ? (
            <ResourceSetupPanel />
          ) : about ? (
            <AboutPage />
          ) : !current ? (
            <p className="text-sm text-muted-foreground">{schema.error?.message ?? '读取任务参数…'}</p>
          ) : (
            <section key={current.key} aria-labelledby={`settings-${current.key}`}>
              {locked && (
                <p role="status" className="mb-3 text-xs text-warning">
                  任务已启用，请停止后修改配置或恢复默认。
                </p>
              )}
              <header className="mb-2 flex items-center gap-3">
                {experimental && <TriangleAlert aria-hidden="true" className="size-4 text-warning" />}
                <h2 id={`settings-${current.key}`} className="flex-1 text-xl font-semibold tracking-tight">
                  {current.title}
                </h2>
                {schema.data?.readonly && <Badge tone="warning">演示模式 · 修改不写盘</Badge>}
              </header>
              <p className="text-sm leading-relaxed text-muted-foreground">{current.desc}</p>
              {current.key === 'patrol' && (
                <p className="mt-3 rounded-lg bg-muted px-3.5 py-2.5 text-xs leading-relaxed text-muted-foreground">
                  小地图持续定位，证据不足时用大地图复核；地图和航线在巡航页选择。
                </p>
              )}
              {experimental && (
                <>
                  <div className="mt-4 flex items-center justify-between gap-4 border-t border-border/60 py-4">
                    <div className="min-w-0 space-y-1">
                      <h3 className="text-sm font-medium">3D地形 <span className="text-xs font-normal text-warning">实验性</span></h3>
                      <p className="text-xs leading-relaxed text-muted-foreground">在左侧导航栏显示「地形」页面（3D 地形模型与航线高度剖面）。</p>
                    </div>
                    <Switch checked={showTerrain3D} onCheckedChange={setShowTerrain3D} aria-label="3D地形" />
                  </div>
                  <details className="border-t border-border/60 pt-3">
                    <summary className="cursor-pointer rounded-lg py-2 text-sm font-medium outline-none focus-visible:ring-[3px] focus-visible:ring-ring">全部配置的适用范围（只读）</summary>
                    <p className="my-2 text-xs leading-relaxed text-muted-foreground">说明各配置当前由哪些功能读取；仅描述配置关系，不代表已验证的效果。</p>
                    <dl className="divide-y divide-border/60">
                      {rawItems.map((item) => {
                        const applicability = configApplicability(item)
                        return (
                          <div key={item.key} className="space-y-1 py-3 text-xs leading-relaxed">
                            <dt className="font-medium">{item.label} · {applicabilityLabels[applicability?.status ?? 'unknown']}</dt>
                            <dd className="text-muted-foreground">{applicability?.scope ?? '适用范围待核对'}</dd>
                            <dd className="text-muted-foreground">消费者：{applicability?.consumer ?? '尚未登记消费者'}</dd>
                            <dd className="text-muted-foreground">{applicability?.reason ?? '服务端尚未提供适用范围，不推断已经生效。'}</dd>
                            {applicability?.context_reason && <dd className="text-warning">当前组合不能新启动：{applicability.context_reason}</dd>}
                          </div>
                        )
                      })}
                    </dl>
                  </details>
                  <OptimizationModules catalog={schema.data?.experiments} items={rawItems} locked={locked} />
                </>
              )}
              <fieldset disabled={locked} className={cn('mt-3', locked && 'opacity-60')}>
                {perceptionMode && <PerceptionModeControl item={perceptionMode} scheme={patrolScheme} locked={locked} />}
                {perceptionModel && <PerceptionModelControl item={perceptionModel} locked={locked} />}
                {!experimental && current.subgroups && current.subgroups.length > 1 ? (
                  <div className="space-y-6 pt-2">
                    {current.subgroups.map((sg) => {
                      const sgCommon = sg.items.filter((item) => !isAdvancedConfig(item.key))
                      if (!sgCommon.length) return null
                      return (
                        <div key={sg.title}>
                          <h3 className="mb-1 border-b border-border/60 pb-1.5 text-xs font-semibold tracking-wide text-muted-foreground">
                            {sg.title}
                          </h3>
                          {sgCommon.map((item) => (
                            <ConfigRow key={item.key} item={item} />
                          ))}
                        </div>
                      )
                    })}
                  </div>
                ) : (
                  commonItems.filter((item) => item !== perceptionModel).map((item) => (
                    <ConfigRow key={item.key} item={item} />
                  ))
                )}
              </fieldset>
              {current.key === 'patrol' && <SpecialKiboAlarmSettings locked={locked} />}
              {advancedItems.length > 0 && (
                <details className="mt-4 border-t border-border/60 pt-3">
                  <summary className="cursor-pointer rounded-lg px-2 py-2 text-sm font-medium outline-none marker:text-muted-foreground focus-visible:ring-[3px] focus-visible:ring-ring">
                    高级参数
                  </summary>
                  <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                    按各项适用说明调整标定与恢复参数，通常保持默认即可。
                  </p>
                  <fieldset disabled={locked} className={cn(locked && 'opacity-60')}>
                    {advancedItems.map((item) => (
                      <ConfigRow key={item.key} item={item} />
                    ))}
                  </fieldset>
                </details>
              )}
            </section>
          )}
        </div>
      </main>
    </div>
  )
}
