import { CheckCircle2, ChevronDown, CircleAlert, LoaderCircle } from 'lucide-react'
import { Collapsible } from 'radix-ui'
import { useEffect, useRef, useState } from 'react'
import { Section } from '@/components/shell/Panel'
import { Button } from '@/components/ui/button'
import { Segmented } from '@/components/ui/segmented'
import { Tip } from '@/components/ui/tooltip'
import { watchPatrolResultScroll } from '@/lib/patrol-result-scroll'
import { useConfigItem, useConfigPending, useConfigSet, useGates, useHealth, useMapPending } from '@/lib/queries'
import { cn } from '@/lib/utils'
import {
  legacyPatrolMode,
  patrolControlOptions,
  patrolNavigationProblem,
  PERCEPTION_MODE_KEY,
  PERCEPTION_EXISTING,
  PATROL_PRODUCT_DEFAULT,
  PATROL_BACKGROUND_KEY,
  PATROL_TWO_STAGE_KEY,
  PATROL_RECOVERY_KEY,
  PATROL_CALIBRATION_KEY,
  PATROL_SCHEME_KEY,
  PATROL_STEER_KEY,
  PATROL_WASD,
  summarizeGates,
} from '@/lib/patrol-state'
import type { ConfigItem } from '@/lib/types'
import { useUi } from '@/stores/ui'

function ScrollingHint({ text, className }: { text: string; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const reducedMotion = useUi((s) => s.reducedMotion)
  useEffect(() => {
    const el = ref.current
    if (el) return watchPatrolResultScroll(el, reducedMotion)
  }, [text, reducedMotion])
  return (
    <Tip content={text} side="bottom">
      <span
        ref={ref}
        className={cn('patrol-result-scroll block min-w-0 max-w-full overflow-x-auto whitespace-nowrap', className)}
      >
        {text}
      </span>
    </Tip>
  )
}

/** 起飞前检查：环境门控折叠成一行摘要，全部通过时默认收起，有问题时自动展开。 */
export function GateSummary() {
  const gates = useGates()
  const health = useHealth()
  const demo = health.data?.simulate === true
  const rows = gates.data?.rows ?? []
  const state = summarizeGates(gates.data?.rows, gates.isPending, gates.error)
  const passed = state.status === 'passed'
  const [choice, setChoice] = useState<{ key: string; open: boolean } | null>(null)
  const key = `${state.status}:${state.detail}`
  const expanded = choice?.key === key ? choice.open : !passed && state.status !== 'loading'

  return (
    <Collapsible.Root open={expanded} onOpenChange={(open) => setChoice({ key, open })}>
      <Collapsible.Trigger
        className={cn(
          'flex w-full items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-colors hover:bg-muted/60',
          !passed ? 'border-warning/40 bg-warning/5' : 'bg-card',
        )}
      >
        {state.status === 'loading' ? (
          <LoaderCircle className="size-4 shrink-0 animate-spin text-muted-foreground" />
        ) : passed ? (
          <CheckCircle2 className="size-4 shrink-0 text-primary" />
        ) : (
          <CircleAlert className="size-4 shrink-0 text-warning" />
        )}
        <span className="min-w-0 flex-1" aria-busy={state.status === 'loading'}>
          <span className="block text-[13px] font-medium">{demo && passed ? '演示环境就绪' : state.title}</span>
          <ScrollingHint
            text={demo ? '仅用于界面预览，不会操控游戏' : state.detail}
            className="text-[11px] text-muted-foreground"
          />
        </span>
        <ChevronDown className={cn('size-4 shrink-0 text-muted-foreground transition-transform', expanded && 'rotate-180')} />
      </Collapsible.Trigger>
      <Collapsible.Content className="mt-1.5 flex flex-col rounded-xl border border-border/60 bg-muted/25 p-1.5">
        {state.status !== 'passed' && state.status !== 'failed' && (
          <p role={state.status === 'error' ? 'alert' : 'status'} className="px-2.5 py-2 text-xs text-warning">
            {state.detail}。检查会自动重试。
          </p>
        )}
        {rows.map((g) => (
          <div key={g.name} className="flex min-w-0 items-center gap-2.5 px-2.5 py-1.5 text-[13px]">
            <span className={cn('size-1.5 shrink-0 rounded-full', g.ok ? 'bg-primary' : 'bg-destructive')} />
            <span className="shrink-0">{g.name}</span>
            <ScrollingHint
              text={g.text}
              className={cn('ml-auto flex-1 text-right text-xs', g.ok ? 'text-muted-foreground' : 'text-destructive')}
            />
          </div>
        ))}
      </Collapsible.Content>
    </Collapsible.Root>
  )
}

export interface ModeConversion {
  converting: boolean
  previousMode: string
  previousScan: string
  error: string
  readonly: boolean
}

/** 分别选择转向控制与导航方案；旧模式需显式切换并等待两项配置确认。 */
export function ModeSection({
  locked,
  conversion,
  onConversionChange,
}: {
  locked: boolean
  conversion: ModeConversion | null
  onConversionChange: (state: ModeConversion) => void
}) {
  const mode = useConfigItem('运行模式')
  const scan = useConfigItem('扫描方式')
  const steer = useConfigItem(PATROL_STEER_KEY)
  const scheme = useConfigItem(PATROL_SCHEME_KEY)
  const perception = useConfigItem(PERCEPTION_MODE_KEY)
  const perceptionMode = perception ? perception.value : PERCEPTION_EXISTING
  const { experimentalUnlocked } = useUi()
  const navigation = {
    steer: steer?.value,
    background: useConfigItem(PATROL_BACKGROUND_KEY)?.value,
    twoStage: useConfigItem(PATROL_TWO_STAGE_KEY)?.value,
    recovery: useConfigItem(PATROL_RECOVERY_KEY)?.value,
    calibration: useConfigItem(PATROL_CALIBRATION_KEY),
  }
  const recommended = scheme?.value === PATROL_PRODUCT_DEFAULT
  const health = useHealth()
  const set = useConfigSet()
  const configPending = useConfigPending()
  const mapPending = useMapPending()
  const inFlight = useRef(false)
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState('')
  const [sessionOnly, setSessionOnly] = useState(false)
  const converting = conversion?.converting === true
  const legacy = legacyPatrolMode(mode?.value, scan?.value)
  const needsConversion = Boolean(legacy || converting || conversion?.error)
  const disabled = locked || converting || saving || configPending || mapPending
  const navigationProblem = patrolNavigationProblem(steer, scheme, false, navigation)
  const save = async (item: ConfigItem | undefined, value: string) => {
    if (
      disabled ||
      inFlight.current ||
      !item ||
      item.value === value ||
      !(item.key === PERCEPTION_MODE_KEY
        ? value === PERCEPTION_EXISTING && item.options.includes(value)
        : patrolControlOptions(item, experimentalUnlocked, navigation).some((option) => option.value === value && !option.disabled))
    )
      return
    inFlight.current = true
    setSaving(true)
    setSaveError('')
    setSessionOnly(false)
    try {
      const result = await set.mutateAsync({ key: item.key, value })
      setSessionOnly(health.data?.readonly === true || result.readonly === true)
    } catch (error) {
      setSaveError(`配置保存失败：${error instanceof Error ? error.message : '请重试'}`)
    } finally {
      inFlight.current = false
      setSaving(false)
    }
  }
  const convert = async () => {
    if (disabled || configPending || mapPending || inFlight.current || !mode || !scan) return
    inFlight.current = true
    const attempt: ModeConversion = {
      converting: true,
      previousMode: String(mode.value),
      previousScan: String(scan.value),
      error: '',
      readonly: false,
    }
    onConversionChange(attempt)
    let scanConfirmed = false
    let readonly = false
    try {
      // 队列不是事务：首项失败不提交次项，次项失败保留首项已确认的值。
      const scanResult = await set.mutateAsync({ key: scan.key, value: '航点位巡航' })
      scanConfirmed = true
      readonly = health.data?.readonly === true || scanResult.readonly === true
      const modeResult = await set.mutateAsync({ key: mode.key, value: '全地图巡航' })
      onConversionChange({ ...attempt, converting: false, readonly: readonly || modeResult.readonly === true })
    } catch (error) {
      onConversionChange({
        ...attempt,
        converting: false,
        readonly,
        error: `${scanConfirmed ? '扫描方式已确认，运行模式切换失败' : '扫描方式切换失败'}：${error instanceof Error ? error.message : '请重试'}`,
      })
    } finally {
      inFlight.current = false
    }
  }
  return (
    <>
      <Section title="转向控制">
        <fieldset disabled={disabled} className={cn('flex flex-col gap-3', disabled && 'opacity-60')}>
          {needsConversion && (
            <div className="space-y-2 text-xs text-warning">
              <p>
                {converting ? '切换前配置' : '当前配置'}：运行模式「
                {converting ? conversion.previousMode : String(mode?.value ?? '未知')}
                」；扫描方式「{converting ? conversion.previousScan : String(scan?.value ?? '未知')}」。
              </p>
              <p>新界面仅支持航线巡航，切换完成后才能开始。已选航线保持不变；全部不勾选表示执行库内全部航线。</p>
              <Button size="sm" variant="outline" disabled={disabled || !mode || !scan} onClick={() => void convert()}>
                {converting ? '正在切换…' : '切换为航线巡航'}
              </Button>
            </div>
          )}
          {steer && steer.options.length > 0 ? (
            <Segmented
              aria-label="转向控制"
              value={String(steer.value ?? '')}
              options={patrolControlOptions(steer).map((option) => ({
                ...option,
                disabled: disabled || option.disabled,
              }))}
              onValueChange={(value) => void save(steer, value)}
            />
          ) : (
            <p role="status" className="text-xs text-warning">
              转向控制不可用，等待任务配置。
            </p>
          )}
          {conversion?.error && (
            <p role="alert" className="text-xs text-destructive">
              {conversion.error}
            </p>
          )}
          {((conversion && !converting && conversion.readonly) || sessionOnly) && (
            <p role="status" className="text-xs text-muted-foreground">
              只读模式：已确认的配置仅对当前会话生效，未写盘。
            </p>
          )}
        </fieldset>
      </Section>
      {experimentalUnlocked ? (
        <Section title="导航选择（实验）">
          <fieldset disabled={disabled} className={cn('flex flex-col gap-2', disabled && 'opacity-60')}>
            {scheme && scheme.options.length > 0 ? (
              <Segmented
                aria-label="导航选择"
                value={String(scheme.value ?? '')}
                options={patrolControlOptions(scheme, experimentalUnlocked, navigation).map((option) => ({
                  ...option, disabled: disabled || option.disabled,
                }))}
                onValueChange={(value) => void save(scheme, value)}
              />
            ) : <p role="status" className="text-xs text-warning">导航选择不可用，等待任务配置。</p>}
            <p className="text-xs text-muted-foreground">基准导航支持 WASD 固定镜头；预留导航暂不可用。</p>
          </fieldset>
        </Section>
      ) : !recommended && (
        <div className="space-y-2 text-xs text-warning">
          <p role="status">当前保存的是非推荐导航，请明确切换后使用普通巡航。</p>
          <Button size="sm" variant="outline"
            disabled={disabled || !patrolControlOptions(scheme, false, navigation).some((option) => !option.disabled)}
            onClick={() => void save(scheme, PATROL_PRODUCT_DEFAULT)}>切换到推荐导航</Button>
        </div>
      )}
      {navigationProblem && <p role="status" className="text-xs text-warning">{navigationProblem}</p>}
      {steer?.value === PATROL_WASD && <p className="text-xs text-warning">WASD 固定镜头仅由实验基准导航支持，推荐导航暂不支持；转向控制不会自动更改。</p>}
      {saveError && <p role="alert" className="text-xs text-destructive">{saveError}</p>}
      {perceptionMode !== PERCEPTION_EXISTING && (
        <div className="space-y-2 text-xs text-warning">
          <p role="status">当前保存了非标准识别方式；可在设置的实验性选项中管理，或在此恢复标准识别。</p>
          <Button size="sm" variant="outline" disabled={disabled || !perception?.options.includes(PERCEPTION_EXISTING)}
            onClick={() => void save(perception, PERCEPTION_EXISTING)}>切换到标准识别</Button>
        </div>
      )}
    </>
  )
}
